from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/'assignment2-data/assignment2-data/mnist'; SRC=ROOT/'experiments/bayes_net/v0_2/feature_pool_diagnostics'; OUT=ROOT/'experiments/bayes_net/v0_2/dag_structure_study'; OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(DATA));from mnist_loader import _read_idx
N=['G','Tu','Tl','V','Ht','Hb','H','A','Rh','Rv','U','L'];FULL=['global_horizontal_gradient_share','upper_horizontal_gradient_share','lower_horizontal_gradient_share','vertical_runs_middle','horizontal_runs_top','horizontal_runs_bottom','hole_count','largest_hole_bbox_ratio','longest_horizontal_run','longest_vertical_run','upper_lateral_bulge','lower_lateral_bulge']
def folds(y):
 r=np.random.default_rng(2024591037);o=[[]for _ in range(3)]
 for c in range(10):
  a=np.flatnonzero(y==c);r.shuffle(a)
  for k,p in enumerate(np.array_split(a,3)):o[k]+=p.tolist()
 return [np.array(sorted(x))for x in o]
def csvw(p,x):
 with open(p,'w',newline='',encoding='utf8')as f:w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def bulge(I):
 out=[]
 for im in I:
  B=im>=64;rr,cc=np.where(B);bw=np.ptp(cc)+1 if len(cc)else 1;z=[]
  for a,b in((0,14),(14,28)):
   rows=np.flatnonzero(B[a:b].any(1))+a
   if len(rows)<6:z.append(0.);continue
   L=[];R=[]
   for g in np.array_split(rows,3):
    q=[np.flatnonzero(B[r])for r in g];L.append(np.median([x.min()for x in q]));R.append(np.median([x.max()for x in q]))
   z.append((R[1]-(R[0]+R[2])/2-((L[0]+L[2])/2-L[1]))/max(1,bw))
  out.append(z)
 return np.asarray(out)
def mi(a,b):
 q=np.zeros((int(a.max()+1),int(b.max()+1)),float)
 for x,y in zip(a,b):q[x,y]+=1
 p=q/q.sum();px=p.sum(1,keepdims=True);py=p.sum(0,keepdims=True);nz=p>0;return float(np.sum(p[nz]*np.log2(p[nz]/(px@py)[nz])))
def cmi(a,b,y):return float(sum(np.mean(y==c)*mi(a[y==c],b[y==c])for c in range(10)))
def disc(A):
 Z=np.zeros_like(A,int);cuts=[]
 for j in range(A.shape[1]):
  cp=np.array([0.5,1.5]) if j==6 else np.unique(np.quantile(A[:,j],[.25,.5,.75]));Z[:,j]=np.digitize(A[:,j],cp);cuts.append(cp.tolist())
 return Z,cuts
def valid(edges):
 par={n:[]for n in N};ok=True
 for a,b in edges:
  if a not in N or b not in N or a==b or par[b]:ok=False
  else:par[b]=[a]
 seen=set();active=set()
 def visit(n):
  if n in active:return False
  if n in seen:return True
  active.add(n)
  if any(not visit(a)for a in par[n]):return False
  active.remove(n);seen.add(n);return True
 return ok and all(visit(n)for n in N)
def run(T,y,V,edges):
 assert valid(edges);Z,cuts=disc(T);W=np.column_stack([np.digitize(V[:,j],np.asarray(cuts[j])) for j in range(V.shape[1])]);par={n:[]for n in N}
 for a,b in edges:par[b]=[a]
 prior=(np.bincount(y,minlength=10)+1)/(len(y)+10);s=np.tile(np.log(prior),(len(V),1));params=9;support=[]
 for j,n in enumerate(N):
  pa=par[n];pj=N.index(pa[0])if pa else None;k=int(max(Z[:,j].max(),W[:,j].max())+1);pk=int(max(Z[:,pj].max(),W[:,pj].max())+1)if pa else 1;cnt=np.ones((10,pk,k))
  for c in range(10):
   for p in range(pk):cnt[c,p]+=np.bincount(Z[(y==c)&((Z[:,pj]==p)if pa else True),j],minlength=k)
  pr=cnt/cnt.sum(2,keepdims=True);params+=10*pk*(k-1);support += [{'feature':n,'child_states':k,'parent_states':pk,'parent_state':pp,'condition_total':int(cnt[:,pp,:].sum()-10*k),'class_parent_support':json.dumps([int(x) for x in (cnt[:,pp,:].sum(1)-k).tolist()])} for pp in range(pk)]
  for c in range(10):s[:,c]+=np.log(pr[c,W[:,pj]if pa else 0,W[:,j]])
 q=s-s.max(1,keepdims=True);P=np.exp(q);P/=P.sum(1,keepdims=True);return np.argmax(s,1),P,support,params
def met(y,p,P):
 cm=np.zeros((10,10),int)
 for a,b in zip(y,p):cm[a,b]+=1
 f=[];r=[]
 for c in range(10):
  t=cm[c,c];pr=t/(cm[:,c].sum()or 1);rc=t/(cm[c].sum()or 1);f.append(2*pr*rc/(pr+rc)if pr+rc else 0);r.append(rc)
 return float(np.mean(p==y)),float(np.mean(f)),float(-np.mean(np.log(np.clip(P[np.arange(len(y)),y],1e-300,1)))),r,cm
def main():
 z=np.load(SRC/'feature_matrix.npz',allow_pickle=True);base=z['values'];y=z['labels'].astype(int);I=_read_idx(DATA/'train-images-idx3-ubyte.gz')[z['sample_index']];fn=list(z['feature_names']);idx=[fn.index(n)for n in FULL[:10]];X=np.c_[base[:,idx],bulge(I)]
 E={'D0_NB':[],'D2a':[('H','A'),('U','L')],'D2b':[('H','A'),('H','L')],'D2c':[('Tu','U'),('Tl','L')],'D2d':[('G','Tu'),('G','Tl')],'D4a':[('H','A'),('Tu','U'),('U','L'),('Ht','Rh')],'D4b':[('H','A'),('H','L'),('G','Tu'),('G','Tl')],'D4c':[('H','A'),('Tu','U'),('Tl','L'),('V','Rv')],'D4d':[('H','A'),('A','L'),('Tu','U'),('Hb','Rv')],'D4e':[('G','Tu'),('Tu','U'),('H','A'),('Ht','Rh')],'D4f':[('H','A'),('L','U'),('U','Tu'),('Ht','Rh')],'D6a':[('H','A'),('G','Tu'),('Tu','U'),('U','L'),('Ht','Rh'),('Hb','Rv')],'D6b':[('H','A'),('H','L'),('G','Tu'),('G','Tl'),('Tu','U'),('Hb','Rv')],'D6c':[('H','A'),('Tu','U'),('Tl','L'),('V','Ht'),('Ht','Rh'),('Hb','Rv')],'D6d':[('H','A'),('A','L'),('G','Tu'),('Tu','U'),('V','Ht'),('Hb','Rv')],'D8a':[('H','A'),('H','L'),('G','Tu'),('G','Tl'),('Tu','U'),('V','Ht'),('Ht','Rh'),('Hb','Rv')],'D8b':[('H','A'),('G','Tu'),('Tu','U'),('U','L'),('L','Tl'),('V','Ht'),('Ht','Rh'),('Hb','Rv')]};assert len(E)==17 and all(valid(e)for e in E.values())
 fs=folds(y);mirows=[]
 for f,val in enumerate(fs):
  tr=np.setdiff1d(np.arange(len(y)),val);Z,_=disc(X[tr])
  for i in range(12):
   for j in range(i+1,12):mirows.append({'fold':f,'feature_a':N[i],'feature_b':N[j],'cmi':cmi(Z[:,i],Z[:,j],y[tr])})
 rows=[];frows=[];preds={};support_rows=[]
 for name,e in E.items():
  p=np.zeros(len(y),int);P=np.zeros((len(y),10))
  for f,val in enumerate(fs):
   tr=np.setdiff1d(np.arange(len(y)),val);a,b,sup,pa=run(X[tr],y[tr],X[val],e);p[val]=a;P[val]=b;support_rows += [{'dag':name,'fold':f,**q} for q in sup];m=met(y[val],a,b);frows.append({'dag':name,'fold':f,'accuracy':m[0],'macro_f1':m[1],'log_loss':m[2],'parameters':pa})
  m=met(y,p,P);rows.append({'dag':name,'extra_edges':len(e),'accuracy':m[0],'macro_f1':m[1],'log_loss':m[2]});preds[name]=(p,m[4]);np.savetxt(OUT/f'confusion_{name}.csv',m[4],delimiter=',',fmt='%d')
 csvw(OUT/'oof_metrics.csv',rows);csvw(OUT/'fold_metrics.csv',frows);csvw(OUT/'conditional_mi.csv',mirows);csvw(OUT/'dag_validation.csv',[{'dag':n,'valid':valid(e),'extra_edges':len(e)}for n,e in E.items()]);csvw(OUT/'cpt_support.csv',support_rows);(OUT/'dag_catalog.json').write_text(json.dumps(E,ensure_ascii=False,indent=2),encoding='utf8');base=preds['D0_NB'][0];csvw(OUT/'confusion_delta.csv',[{'dag':n,'base_correct_new_wrong':int(((base==y)&(p!=y)).sum()),'base_wrong_new_correct':int(((base!=y)&(p==y)).sum())}for n,(p,_)in preds.items()]);
 class_rows=[]
 for n,(_,cm) in preds.items():
  for c in range(10):
   t=cm[c,c];pr=t/(cm[:,c].sum()or 1);rc=t/(cm[c].sum()or 1);class_rows.append({'dag':n,'digit':c,'precision':pr,'recall':rc,'f1':2*pr*rc/(pr+rc)if pr+rc else 0})
 csvw(OUT/'class_metrics.csv',class_rows);best=max(rows,key=lambda x:x['macro_f1']);(OUT/'config.json').write_text(json.dumps({'features':dict(zip(N,FULL)),'q':4,'alpha':1.0,'seed':2024591037,'dags':E},ensure_ascii=False,indent=2),encoding='utf8');(OUT/'summary.json').write_text(json.dumps({'status':'completed','dags':17,'baseline':rows[0],'best':best,'top3':sorted(rows,key=lambda x:x['macro_f1'],reverse=True)[:3]},ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'dags':17,'baseline':rows[0],'best':best},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
