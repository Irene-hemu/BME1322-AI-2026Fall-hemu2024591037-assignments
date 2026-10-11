"""Frozen final-AI study: serial single-variable ablation, replayable paired games."""
import argparse,hashlib,json,subprocess,sys,time,statistics,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ai_loader import load_ai
OUT=ROOT/'experiments/final_evidence/06_final_algorithm_study'
BASE=OUT/'sources/final_ai.py'
VARIANTS={
 'no_compound_evaluation':('use_compound_evaluation','False'),
 'no_opponent_vct':('use_opponent_vct_defense','False'),
 'no_remote_candidates':('use_remote_candidates','False'),
 'no_local_scan':('use_local_win_scan','False'),
 'no_vct_cache':('use_vct_transposition','False'),
 'no_compound_order':('use_compound_candidate_order','False'),
 'no_graph_forks':('use_window_graph_forks','False'),
 'no_graph_details':('use_window_graph_details','False'),
 'no_tactical_cap':('tactical_cap_seconds','float("inf")'),
 'no_attack_cap':('vct_attack_cap_seconds','float("inf")'),
 'no_defense_cap':('vct_defense_cap_seconds','float("inf")'),
}
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def measure(source,cases,repeats,budget):
 cls,_=load_ai(source);samples=[];raw=[]
 for case in cases:
  rows=[]
  for repeat in range(repeats):
   board=copy.deepcopy(case['board']);original=copy.deepcopy(board)
   ai=cls(case['player_to_move'],case['board_size'],case['win_length'])
   started=time.perf_counter();error=None;move=None
   try:move=ai.get_move(board,tuple(case['last_opponent_move']) if case['last_opponent_move'] else None,budget)
   except Exception as exc:error=repr(exc)
   elapsed=time.perf_counter()-started
   legal=type(move) is tuple and len(move)==2 and all(type(v) is int for v in move) and all(0<=v<len(board) for v in move) and original[move[0]][move[1]]==0
   row=dict(id=case['id'],repeat=repeat,move=move,seconds=elapsed,legal=legal,input_unchanged=board==original,timeout=elapsed>budget,error=error,passed=legal and list(move) in case['acceptable_moves'],depth=ai.last_completed_depth,nodes=ai.nodes_searched,checks=ai.tactical_checks,phases=ai.phase_seconds)
   rows.append(row);raw.append(row)
  samples.append(dict(id=case['id'],passed=all(r['passed'] for r in rows),moves=[r['move'] for r in rows],median_seconds=statistics.median(r['seconds'] for r in rows),max_seconds=max(r['seconds'] for r in rows),median_completed_depth=statistics.median(r['depth'] for r in rows),median_nodes=statistics.median(r['nodes'] for r in rows)))
 return dict(cases_passed=sum(r['passed'] for r in samples),cases_total=len(samples),samples=samples,calls=raw,violations=[r for r in raw if not r['legal'] or not r['input_unchanged'] or r['timeout'] or r['error']])

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args()
 OUT=args.output.resolve();BASE=OUT/'sources/final_ai.py'
 if (OUT/'ablation_performance.json').exists():
  raise ValueError('性能批次已经存在，请使用新输出目录，避免混入或覆盖旧结果')
 cases=json.loads((ROOT/'tests/fixtures/tactics_dev.json').read_text(encoding='utf-8'))
 heavy=json.loads((ROOT/'tests/fixtures/ablation_5s.json').read_text(encoding='utf-8'))
 dump(OUT/'tactics_fixture.json',cases);dump(OUT/'heavy_fixture.json',heavy)
 results={}
 for name,settings in [('baseline_before',None),*VARIANTS.items(),('baseline_after',None)]:
  source=BASE
  if settings:
   attr,value=settings;source=OUT/'sources'/f'{name}.py'
   source.write_text('import importlib.util\nfrom pathlib import Path\n_s=importlib.util.spec_from_file_location("frozen_final",Path(__file__).with_name("final_ai.py"))\n_m=importlib.util.module_from_spec(_s)\n_s.loader.exec_module(_m)\nclass GomokuAI(_m.GomokuAI):\n    def __init__(self,*args):\n        super().__init__(*args)\n        self.'+attr+' = '+value+'\n',encoding='utf-8')
  results[name]={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'toggle':settings,'tactics':measure(str(source),cases,3,5),'heavy':measure(str(source),heavy,3,5)}
  dump(OUT/'ablation_performance.json',results);print('measured',name,flush=True)
 # Keep games after the continuous performance block to avoid timing contention.
 for name in VARIANTS:
  subprocess.run([sys.executable,str(ROOT/'evaluation/run_iterations.py'),str(OUT/'sources'/f'{name}.py'),str(BASE),'--output',str(OUT/f'paired_{name}'),'--time','5','--openings','1','--configs','7x4,9x4','--opening-modes','quiet','--seed','20261011','--skip-probes'],check=True)
 dump(OUT/'completed.json',{'performance_variants':11,'paired_games_per_variant':4,'overall_games':sum(v['games'] for v in json.loads((OUT/'overall/summary.json').read_text(encoding='utf-8'))['by_config'].values())})
