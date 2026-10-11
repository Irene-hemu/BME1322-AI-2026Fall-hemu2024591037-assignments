"""Render the regression fixture and independently verify its forcing replies."""
from pathlib import Path
import ast,copy,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from gomoku_game import GomokuGame
fixture=ROOT/'tests/test_vct_counterattack.py'
tree=ast.parse(fixture.read_text(encoding='utf-8'))
moves=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MOVES' for t in n.targets))
game=GomokuGame(15,5)
for move in moves:game.play_move(*move)
def wins(player):
    result=[]
    for r in range(15):
        for c in range(15):
            if game.board[r][c]:continue
            trial=copy.deepcopy(game);trial.current_player=player;trial.play_move(r,c)
            if trial.winner==player:result.append((r,c))
    return result
states=[];lines=[((6,7),(9,7)),((7,4),(7,7)),((6,5),(9,8))]
attacks=[(9,7),(7,6),(9,8)]
replies=[[(10,7)],[(7,3)],[(5,4),(10,9)]]
for i,attack in enumerate(attacks):
    game.play_move(*attack);moves.append(attack)
    assert wins(1)==replies[i]
    assert wins(2)==[]
    states.append(list(moves))
    if i<2:
        game.play_move(*replies[i][0]);moves.append(replies[i][0])
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'path','font.size':12})
fig=plt.figure(figsize=(15.6,8.6),facecolor='white')
ink='#233247';blue='#3478AD';orange='#B97627';green='#23866C'
fig.text(.045,.95,'防守方如何用连续反击夺取先手',fontsize=23,weight='bold',color=ink)
fig.text(.045,.905,'15×15，K=5  ·  白 20=(7,9) 之后  ·  黑棋以冲四迫使白棋连续封堵',fontsize=12,color='#526171')
titles=['A  黑 21：冲四夺先','B  黑 23：继续迫防','C  黑 25：形成双胜点']
subtitles=['(9,7) 补成竖向四连','(7,6) 补成横向四连','(9,8) 补成斜向活四']
for i,left in enumerate([.045,.365,.685]):
    fig.text(left,.848,titles[i],fontsize=16,weight='bold',color=orange)
    fig.text(left,.81,subtitles[i],fontsize=12,color=ink)
    ax=fig.add_axes([left,.285,.27,.49]);ax.set_facecolor('#FAF8F2')
    ax.set_xlim(2.5,11.5);ax.set_ylim(11.5,2.5);ax.set_aspect('equal')
    ax.set_xticks(range(3,12));ax.set_yticks(range(3,12));ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5,labelsize=9,colors='#657181')
    for n in range(3,12):
        ax.plot([3,11],[n,n],color='#CEC9BD',lw=.8,zorder=0)
        ax.plot([n,n],[3,11],color='#CEC9BD',lw=.8,zorder=0)
    for spine in ax.spines.values():spine.set_visible(False)
    (r0,c0),(r1,c1)=lines[i]
    ax.plot([c0,c1],[r0,r1],color=orange,lw=9,alpha=.30,zorder=1)
    for ply,(r,c) in enumerate(states[i],1):
        black=ply%2==1;current=ply==21+2*i
        ax.add_patch(Circle((c,r),.30,facecolor='#26313C' if black else 'white',edgecolor=orange if current else '#26313C',lw=2 if current else 1,zorder=3))
        if current:ax.add_patch(Circle((c,r),.40,facecolor='none',edgecolor=orange,lw=1.8,zorder=4))
        if ply>=20:ax.text(c,r,str(ply),ha='center',va='center',fontsize=9,weight='bold',color='white' if black else ink,zorder=5)
    for j,(r,c) in enumerate(replies[i]):
        ax.add_patch(Circle((c,r),.32,facecolor='#E8F3EF',edgecolor=green,lw=1.8,ls='--',zorder=4))
        ax.text(c,r,str(22+i*2) if i<2 else ['a','b'][j],ha='center',va='center',color=green,fontsize=10,weight='bold',zorder=5)
    fig.text(left,.256,['白 22 必须封堵 (10,7)','白 24 必须封堵 (7,3)','a=(5,4)，b=(10,9)'][i],fontsize=12,weight='bold',color=green)
    fig.text(left,.211,['黑方一步胜点：仅 (10,7)','黑方一步胜点：仅 (7,3)','白棋只能封一端，黑棋在另一端获胜'][i],fontsize=11,color=ink)
    fig.text(left,.172,'此时白方无一步获胜着',fontsize=10,color='#657181')
fig.text(.045,.104,'新增的搜索应手：将黑棋 (9,7) 这类能够制造一步胜点的反击纳入防守集合，再递归检查攻防转换。',fontsize=12,weight='bold',color=blue)
fig.text(.045,.055,'棋盘为局部；坐标从 0 开始。橙圈为当前黑棋攻击，绿色虚线圆为尚未落子的封堵点／胜点；后图保留前图的实际应手。',fontsize=10,color='#657181')
out=ROOT/'docs/figs'
for ext in ['png','svg']:fig.savefig(out/f'防守反击三步示意.{ext}',dpi=180,facecolor='white')
svg=out/'防守反击三步示意.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
plt.close(fig)
(out/'防守反击三步示意.json').write_text(json.dumps({'source':'tests/test_vct_counterattack.py','states':states,'black_attacks':attacks,'black_winning_points':replies,'white_winning_points':[[],[],[]],'coordinate_order':'row,col; zero-based'},ensure_ascii=False,indent=2),encoding='utf-8')
print('Verified all three black winning-point sets and absence of white immediate wins; wrote PNG/SVG/source data.')
