import json,subprocess,sys,traceback
from pathlib import Path
from datetime import datetime,timezone
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
def status(state,**extra):
 data={'state':state,'updated_utc':datetime.now(timezone.utc).isoformat(),**extra}
 temp=OUT/'status.tmp';temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(OUT/'status.json')
completed=[]
try:
 for item in plan['configs']:
  config=item['config'];status('running',config=config,completed_configs=completed)
  command=[sys.executable,'-X','utf8',str(ROOT/'assignment1/evaluation/run_iterations.py'),str(OUT/'sources/after_bf.py'),str(OUT/'sources/before_bf.py'),'--output',str(OUT/config),'--time','5','--openings',str(item['openings']),'--configs',config,'--opening-modes','quiet','--seed',str(plan['seed']),'--skip-probes']
  with (OUT/(config+'.log')).open('w',encoding='utf-8') as log:
   subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  completed.append(config)
 status('complete',completed_configs=completed,total_games=plan['total_games'])
except BaseException:
 status('failed',completed_configs=completed,error=traceback.format_exc())
 raise
