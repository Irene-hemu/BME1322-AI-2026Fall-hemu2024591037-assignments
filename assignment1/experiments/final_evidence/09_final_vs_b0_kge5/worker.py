import json,subprocess,sys,traceback,re,hashlib
from pathlib import Path
from datetime import datetime,timezone
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
def status(state,**extra):
 data={'state':state,'updated_utc':datetime.now(timezone.utc).isoformat(),**extra}
 temp=OUT/'status.tmp';temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(OUT/'status.json')
def update_report():
 rows=[];w=l=d=0;violations=0
 for item in plan['configs']:
  c=item['config'];v=json.loads((OUT/c/'summary.json').read_text(encoding='utf-8'))['by_config'][c]
  assert v['games']==2*item['openings'],c
  w+=v['wins'];l+=v['losses'];d+=v['draws'];violations+=len(v['violations'])
  n,k=c.split('x');rows.append(f"| {n}×{n}，K={k} | {v['games']} | {v['wins']} | {v['losses']} | {v['draws']} | {v['score_rate']:.1%} | {v['mean_seconds']:.3f} s |")
 rate=(w+d/2)/(w+l+d)
 result={'wins':w,'losses':l,'draws':d,'games':w+l+d,'score_rate':rate,'violations':violations}
 (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 abstract=f'在六组配置、32 局五秒换色对局中，本文算法对基础算法 B0 取得 {w} 胜 {l} 负 {d} 和，得分率为 {rate:.1%}。'
 body='#### 本文算法与 B0 的整体比较\n\n正式算法采用 BF 修复版 F。对比逐项沿用修复前后实验保存的六组配置与冻结开局：9×9/K=4 两局，9×9/K=5、11×11/K=5、15×15/K=5、13×13/K=6、15×15/K=7 各六局。全部五秒预算、换色配对，源码哈希与逐手棋谱独立保存。\n\n| 配置 | 局数 | F 胜 | B0 胜 | 和棋 | F 得分率 | F 平均每步时间 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n'+'\n'.join(rows)+f'\n| 合计 | 32 | **{w}** | **{l}** | **{d}** | **{rate:.1%}** | — |\n\n本批记录协议违规 {violations} 项。短强制胜筛查与换色控制用于减少预置开局的影响，结果按配置分别解释。[实验设置与完整结果](experiments/final_evidence/09_final_vs_b0_kge5/README.md)、[汇总](experiments/final_evidence/09_final_vs_b0_kge5/summary.json)。\n'
 (OUT/'report_results.md').write_text(body,encoding='utf-8')
 report=ROOT/'assignment1/report.md';s=report.read_text(encoding='utf-8')
 for name,value in [('FINAL_B0_RESULTS',body),('FINAL_B0_ABSTRACT',abstract)]:
  pattern=r'(<!-- '+name+r'_START -->)[\s\S]*?(<!-- '+name+r'_END -->)'
  if len(re.findall(pattern,s))!=1:return 'saved_results_only_markers_changed'
  s=re.sub(pattern,lambda m:m[1]+'\n'+value+'\n'+m[2],s)
 backup=OUT/'report_before_results.md';backup.write_bytes(report.read_bytes())
 report.write_text(s,encoding='utf-8')
 return 'updated_abstract_and_result_section'
completed=[]
try:
 for item in plan['configs']:
  c=item['config'];status('running',config=c,completed_configs=completed)
  cmd=[sys.executable,'-X','utf8',str(ROOT/'assignment1/evaluation/run_iterations.py'),str(OUT/'sources/final_ai.py'),str(OUT/'sources/b0.py'),'--output',str(OUT/c),'--time','5','--openings',str(item['openings']),'--configs',c,'--opening-modes','quiet','--seed',str(plan['seed']),'--skip-probes','--resume']
  with (OUT/(c+'.log')).open('a',encoding='utf-8') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  completed.append(c)
 result=update_report();status('complete',completed_configs=completed,total_games=32,report_update=result)
except BaseException:
 status('failed',completed_configs=completed,error=traceback.format_exc());raise
