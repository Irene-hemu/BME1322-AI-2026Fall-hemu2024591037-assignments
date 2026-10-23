from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/'assignment2-data/assignment2-data/mnist'; SRC=ROOT/'experiments/bayes_net/v0_2/feature_pool_diagnostics'; OUT=ROOT/'experiments/bayes_net/v0_2/feature_nb_incremental'; OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(DATA));from mnist_loader import _read_idx
def folds(y):
 r=np.random.default_rng(2024591037);o=[[]for _ in range(3)]
 for c in range(10):
  a=np.flatnonzero(y==c);r.shuffle(a)
  for k,p in enumerate(np.array_split(a,3)):o[k]+=p.tolist()
 return [np.array(sorted(x))for x in o]
def csvw(p,x):
 with open(p,'w',newline='',encoding='utf8')as f:w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def newfeat(I):
 out=[]
 for im in I:
  B=im>=64;rr,cc=np.where(B);bw=np.ptp(cc)+1 if len(cc)else 1;bs=[]
  for a,b in((0,14),(14,28)):
   rows=np.flatnonzero(B[a:b].any(1))+a
   if len(rows)<6:bs.append(0.);continue
   L=[];R=[]
   for g in np.array_split(rows,3):
    z=[np.flatnonzero(B[r])for r in g];L.append(np.median([q.min()for q in z]));R.append(np.median([q.max()for q in z]))
   bs.append(float((R[1]-(R[0]+R[2])/2-((L[0]+L[2])/2-L[1]))/max(1,bw)))
  u,l=bs;lat=[]
  for a,b in((0,14),(14,28)):
   z=B[a:b];le=z[:,:14].sum();ri=z[:,14:].sum();lat.append((ri-le)/(ri+le)if le+ri else 0.)
  out.append([u,l,u-l,-u*l,lat[0],lat[1],lat[0]-lat[1]])
 return np.asarray(out,float)
def run(A,y,B,names):
 Z=[];V=[];states=[]
 for j,n in enumerate(names):
  cp=np.array([0.5,1.5]) if n=='hole_count' else np.unique(np.quantile(A[:,j],[.25,.5,.75]));Z.append(np.digitize(A[:,j],cp));V.append(np.digitize(B[:,j],cp))
 Z=np.asarray(Z).T;V=np.asarray(V).T;prior=(np.bincount(y,minlength=10)+1)/(len(y)+10);s=np.tile(np.log(prior),(len(B),1));counts=[]
 for j in range(len(names)):
  k=max(Z[:,j].max(initial=0),V[:,j].max(initial=0))+1;states.append(int(k));cnt=np.ones((10,k))
  for c in range(10):cnt[c]+=np.bincount(Z[y==c,j],minlength=k)
  counts.append(cnt);p=cnt/cnt.sum(1,keepdims=True)
  for c in range(10):s[:,c]+=np.log(p[c,V[:,j]])
 q=s-s.max(1,keepdims=True);p=np.exp(q);p/=p.sum(1,keepdims=True);return np.argmax(s,1),p,states,counts
def met(y,p,P):
 cm=np.zeros((10,10),int)
 for a,b in zip(y,p):cm[a,b]+=1
 fs=[];rc=[]
 for c in range(10):
  t=cm[c,c];pr=t/(cm[:,c].sum()or 1);r=t/(cm[c].sum()or 1);fs.append(2*pr*r/(pr+r)if pr+r else 0);rc.append(r)
 return float(np.mean(p==y)),float(np.mean(fs)),float(-np.mean(np.log(np.clip(P[np.arange(len(y)),y],1e-300,1)))),rc,cm
def main():
 z=np.load(SRC/'feature_matrix.npz',allow_pickle=True);X=z['values'];y=z['labels'].astype(int);names=[str(x)for x in z['feature_names']];I=_read_idx(DATA/'train-images-idx3-ubyte.gz')[z['sample_index']];N=['upper_lateral_bulge','lower_lateral_bulge','bulge_upper_lower_delta','bulge_opposition_score','upper_ink_laterality','lower_ink_laterality','ink_laterality_delta'];X=np.c_[X,newfeat(I)];names+=N;S=['global_horizontal_gradient_share','upper_horizontal_gradient_share','lower_horizontal_gradient_share','vertical_runs_middle','horizontal_runs_top','horizontal_runs_bottom','hole_count','largest_hole_bbox_ratio','longest_horizontal_run','longest_vertical_run'];C={'E0_S':S};A=['upper_diagonal45_gradient_share','lower_diagonal45_gradient_share','lower_vertical_gradient_share','global_vertical_gradient_share','horizontal_runs_middle','z3x3_12_density','z3x3_23_density','z3x3_32_density','z3x3_22_relative','aspect_ratio','foreground_ratio','bbox_fill','largest_hole_vertical_position'];C.update({f'A{i+1:02d}':S+[n]for i,n in enumerate(A)});P=[('horizontal_runs_middle','lower_diagonal45_gradient_share'),('horizontal_runs_middle','z3x3_23_density'),('z3x3_12_density','z3x3_23_density'),('z3x3_23_density','z3x3_32_density'),('upper_diagonal45_gradient_share','lower_diagonal45_gradient_share'),('lower_vertical_gradient_share','lower_diagonal45_gradient_share'),('aspect_ratio','foreground_ratio'),('z3x3_22_relative','lower_diagonal45_gradient_share'),('largest_hole_vertical_position','horizontal_runs_middle')];C.update({f'B{i+1:02d}':S+list(p)for i,p in enumerate(P)});C.update({'C01':[n for n in S if n!='global_horizontal_gradient_share'],'C02':[n for n in S if n!='largest_hole_bbox_ratio'],'C03':[n for n in S if n!='longest_horizontal_run'],'C04':[n for n in S if n!='hole_count'],'C05':[('lower_diagonal45_gradient_share'if n==S[0]else n)for n in S],'C06':[('largest_hole_vertical_position'if n==S[7]else n)for n in S],'C07':[('horizontal_runs_middle'if n==S[8]else n)for n in S],'C08':[('z3x3_23_density'if n==S[0]else n)for n in S],'C09':[n for n in S if n not in(S[0],S[7])]+['lower_vertical_gradient_share','z3x3_23_density']});C['D01']=[n for n in S if n not in(S[0],S[7])]+['upper_diagonal45_gradient_share','lower_diagonal45_gradient_share','horizontal_runs_middle','z3x3_23_density'];C['D02']=[n for n in S if n!=S[0]]+['z3x3_12_density','z3x3_23_density','z3x3_32_density'];C['D03']=[n for n in S if n!=S[7]]+['global_vertical_gradient_share','lower_diagonal45_gradient_share','aspect_ratio'];H=[['upper_lateral_bulge'],['lower_lateral_bulge'],['bulge_upper_lower_delta'],['upper_lateral_bulge','lower_lateral_bulge'],['upper_ink_laterality','lower_ink_laterality'],['ink_laterality_delta'],['bulge_upper_lower_delta','horizontal_runs_middle'],[n for n in S if n!=S[0]]+['bulge_upper_lower_delta','upper_ink_laterality','lower_ink_laterality']];C.update({f'H{i+1:02d}':S+x if i<7 else x for i,x in enumerate(H)});assert len(C)==43 and all(len(x)==len(set(x))and 6<=len(x)<=12 and all(n in names for n in x)for x in C.values());ix={n:i for i,n in enumerate(names)};fs=folds(y);rows=[];preds={}
 frows=[]
 for k,cn in C.items():
  p=np.zeros(len(y),int);Pp=np.zeros((len(y),10));
  for val in fs:
   tr=np.setdiff1d(np.arange(len(y)),val);cols=[ix[n]for n in cn];a,b,st,ct=run(X[tr][:,cols],y[tr],X[val][:,cols],cn);p[val]=a;Pp[val]=b;mm=met(y[val],a,b);frows.append({'experiment':k,'fold':len(frows)%3,'accuracy':mm[0],'macro_f1':mm[1],'log_loss':mm[2]})
  m=met(y,p,Pp);rows.append({'experiment':k,'nodes':len(cn),'accuracy':m[0],'macro_f1':m[1],'log_loss':m[2],**{f'recall_{c}':m[3][c]for c in range(10)}});preds[k]=(p,m[4]);np.savetxt(OUT/f'confusion_{k}.csv',m[4],delimiter=',',fmt='%d')
 csvw(OUT/'oof_metrics.csv',rows);csvw(OUT/'fold_metrics.csv',frows);csvw(OUT/'class_metrics.csv',rows);csvw(OUT/'experiment_plan.csv',[{'experiment':k,'nodes':len(v),'features':'|'.join(v)}for k,v in C.items()]);base=preds['E0_S'][0];d=[]
 for k,(p,cm)in preds.items():d.append({'experiment':k,'accuracy_delta':float(np.mean(p==y)-np.mean(base==y)),'base_correct_new_wrong':int(((base==y)&(p!=y)).sum()),'base_wrong_new_correct':int(((base!=y)&(p==y)).sum()),**{f'{a}_to_{b}_delta':int(((y==a)&(base==b)).sum()-((y==a)&(p==b)).sum())for a,b in[(3,5),(5,3),(2,5),(3,2),(6,2)]}});csvw(OUT/'confusion_delta.csv',d);cur=[]
 for j,n in enumerate(N):
  for c in(2,3,5,6):cur.append({'feature':n,'digit':c,'mean':float(X[y==c,ix[n]].mean()),'std':float(X[y==c,ix[n]].std()),'zero_fraction':float(np.mean(X[y==c,ix[n]]==0))})
 csvw(OUT/'curvature_feature_diagnostics.csv',cur);best=max(rows,key=lambda x:x['macro_f1']);(OUT/'config.json').write_text(json.dumps({'baseline':'E0_S','q':4,'alpha':1.0,'combos':C,'new_features':N,'fold_seed':2024591037,'validation_used':False,'dag_changed':False},ensure_ascii=False,indent=2),encoding='utf8');(OUT/'summary.json').write_text(json.dumps({'status':'completed','groups':43,'baseline':rows[0],'best':best,'top5':sorted(rows,key=lambda x:x['macro_f1'],reverse=True)[:5],'new_features_finite':bool(np.isfinite(X[:,-7:]).all())},ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'groups':43,'baseline':rows[0],'best':best},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
