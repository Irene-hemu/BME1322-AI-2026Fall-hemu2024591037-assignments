"""Draw the E032 recorded continuation example; no AI reruns or invented moves."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiments/archive/historical_runs/E032_compound_eval/ablation.json'
OUT = ROOT / 'docs/figs'
records = json.loads(SOURCE.read_text(encoding='utf-8'))
off = [g for g in records if not g['compound']]
on = [g for g in records if g['compound']]
prefix = records[0]['moves'][:7]
assert all(g['moves'][:7] == prefix for g in records)
assert [g['winner'] for g in off] == [1, 1, 1]
assert [g['winner'] for g in on] == [2, 0, 2]
assert all(g['moves'][7] == [8, 7] for g in on)
assert all(g['moves'][8] == [9, 7] for g in off)

def position(moves):
    board = [[0]*15 for _ in range(15)]
    for i,(r,c) in enumerate(moves):
        assert not board[r][c]
        board[r][c] = 1 if i%2 == 0 else 2
    return board

def support(board, point=(9,7), player=1):
    """Independent enumeration of unblocked K=5 windows through an empty point."""
    r,c = point
    assert board[r][c] == 0
    values = {}
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        best=0
        for offset in range(5):
            cells=[(r+(j-offset)*dr,c+(j-offset)*dc) for j in range(5)]
            if any(not(0<=rr<15 and 0<=cc<15) for rr,cc in cells):continue
            pieces=[board[rr][cc] for rr,cc in cells]
            n=pieces.count(player)
            if 3-player not in pieces and n>=2:best=max(best,10**n)
        if best:values[f'{dr},{dc}']=best
    top=sorted(values.values(),reverse=True)
    return values,5*sum(top[:2]) if len(top)>=2 else 0

states=[prefix,off[0]['moves'][:8],on[0]['moves'][:8]]
verified=[support(position(m)) for m in states]
assert [x[1] for x in verified] == [1000,1000,0]
font = Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'path','font.size':12})
fig=plt.figure(figsize=(15.6,8.2),facecolor='white')
ink='#233247'; blue='#3478AD'; green='#23866C'; amber='#B97627'
fig.text(.045,.95,'复合评价如何改变第 8 手的选择',fontsize=23,weight='bold',color=ink)
fig.text(.045,.90,'E032 实战续局  ·  15×15，K=5  ·  白棋行棋  ·  同一第 7 手后局面',fontsize=12,color='#526171')
panels=[(.045,'A  共同起点','两个方向共享空点 x',blue),(.365,'B  关闭复合评价','白 8 延长已有竖线',amber),(.685,'C  开启复合评价','白 8 先切断对手连接',green)]
for i,(left,title,subtitle,color) in enumerate(panels):
    fig.text(left,.841,title,color=color,fontsize=16,weight='bold')
    fig.text(left,.799,subtitle,color=ink,fontsize=13)
    ax=fig.add_axes([left,.28,.27,.48])
    ax.set_facecolor('#FAF8F2')
    ax.set_xlim(3.5,10.5);ax.set_ylim(10.5,3.5);ax.set_aspect('equal')
    ax.set_xticks(range(4,11));ax.set_yticks(range(4,11))
    ax.xaxis.tick_top();ax.tick_params(length=0,labelsize=10,pad=5,colors='#657181')
    for n in range(4,11):
        ax.plot([4,10],[n,n],color='#CEC9BD',lw=.8,zorder=0)
        ax.plot([n,n],[4,10],color='#CEC9BD',lw=.8,zorder=0)
    for spine in ax.spines.values():spine.set_visible(False)
    # Highlight two specific supporting paths. These are connections, not forced wins.
    ax.plot([5,9],[7,11],color=blue,lw=5,alpha=.27,zorder=1,clip_on=True)
    if i<2:ax.plot([7,7],[6,10],color=blue,lw=5,alpha=.27,zorder=1)
    else:
        ax.plot([7,7],[6,7.68],color=blue,lw=5,alpha=.27,zorder=1)
        ax.plot([7,7],[8.35,10],color='#A5ABB0',lw=2,ls='--',alpha=.7,zorder=1)
    if i==1:ax.plot([6,6],[5,7],color=amber,lw=6,alpha=.22,zorder=1)
    ax.add_patch(Circle((7,9),.27,facecolor='white',edgecolor=blue,lw=1.8,ls='--',zorder=2))
    ax.text(7,9,'x',ha='center',va='center',color=blue,fontsize=12,zorder=3)
    for ply,(r,c) in enumerate(states[i],1):
        black=ply%2==1
        if ply==8:ax.add_patch(Circle((c,r),.40,facecolor=color,edgecolor='none',alpha=.20,zorder=2))
        ax.add_patch(Circle((c,r),.29,facecolor='#26313C' if black else 'white',edgecolor=color if ply==8 else '#26313C',lw=2 if ply==8 else 1.1,zorder=4))
        ax.text(c,r,str(ply),ha='center',va='center',color='white' if black else ink,fontsize=11,weight='bold',zorder=5)
    if i==0:label='x=(9,7)：竖向与斜向各有两枚黑子'
    elif i==1:label='白 8=(5,6)；随后黑棋实走 (9,7)'
    else:label='白 8=(8,7)：阻断通向 x 的竖向窗口'
    fig.text(left,.258,label,fontsize=11,color=ink)
    fig.text(left,.205,['黑方交汇项 C黑(x) = 1000','黑方交汇项 C黑(x) = 1000','黑方交汇项 C黑(x) = 0'][i],fontsize=13,weight='bold',color=color)
    fig.text(left,.16,['同方向取最强支持，再合并两个方向','三次关闭评价续局：白棋 0 胜 3 负','三次开启评价续局：白棋 2 胜 1 和'][i],fontsize=11,color='#526171')
fig.text(.045,.09,'图中为棋盘局部，行向下、列向右，坐标从 0 开始；棋子数字为手数，虚线圆 x 是尚未落子的交汇点。',fontsize=10,color='#657181')
fig.text(.045,.051,'B 展示第 1 次关闭评价记录；另两次白 8 为 (4,6)、(5,6)。交汇项按各面板局面计算，仅表示该点的复合特征。',fontsize=10,color='#657181')
OUT.mkdir(exist_ok=True)
for ext in ['png','svg']:
    fig.savefig(OUT/f'复合评价实战落点对照.{ext}',dpi=180,facecolor='white')
svg = OUT/'复合评价实战落点对照.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
plt.close(fig)
(OUT/'复合评价实战落点对照.json').write_text(json.dumps({'source':str(SOURCE.relative_to(ROOT)).replace('\\','/'),'prefix':prefix,'off_eighth_moves':[g['moves'][7] for g in off],'on_eighth_moves':[g['moves'][7] for g in on],'off_winners':[g['winner'] for g in off],'on_winners':[g['winner'] for g in on],'black_support_at_9_7':[{'directions':v,'compound':c} for v,c in verified]},ensure_ascii=False,indent=2),encoding='utf-8')
print('Verified six recorded games and three diagram feature values; wrote PNG, SVG and source data.')
