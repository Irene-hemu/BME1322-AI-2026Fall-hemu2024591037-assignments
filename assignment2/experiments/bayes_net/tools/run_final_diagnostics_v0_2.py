import csv,json,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/'assignment2-data/assignment2-data/mnist'; OUT=ROOT/'experiments/bayes_net/v0_2/final_diagnostics'; (OUT/'details').mkdir(parents=True,exist_ok=True)
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
dag=load(ROOT/'experiments/bayes_net/tools/run_dag_structure_study_v0_2_05.py','dag'); feat=load(ROOT/'experiments/bayes_net/tools/run_feature_pool_diagnostics_v0_2_02.py','feat')
def cw(p,rows):
 with open(p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(y,p,P):
 cm=np.zeros((10,10),int)
 for a,b in zip(y,p):cm[a,b]+=1
 rows=[];f1=[]
 for c in range(10):
  tp=cm[c,c]; pr=tp/max(cm[:,c].sum(),1); r=tp/max(cm[c].sum(),1); rows.append({'class':c,'support':int(cm[c].sum()),'precision':pr,'recall':r,'f1':2*pr*r/max(pr+r,1e-12)});f1.append(rows[-1]['f1'])
 return cm,rows,float(np.mean(p==y)),float(np.mean(f1)),float(-np.mean(np.log(np.clip(P[np.arange(len(y)),y],1e-300,1))))
def main():
 allI=dag._read_idx(DATA/'train-images-idx3-ubyte.gz'); ally=dag._read_idx(DATA/'train-labels-idx1-ubyte.gz').astype(int); tridx=np.load(DATA/'splits/train_indices.npy'); vaidx=np.load(DATA/'splits/validation_indices.npy'); testI=dag._read_idx(DATA/'t10k-images-idx3-ubyte.gz'); testy=dag._read_idx(DATA/'t10k-labels-idx1-ubyte.gz').astype(int)
 z=np.load(ROOT/'experiments/bayes_net/v0_2/feature_pool_diagnostics/feature_matrix.npz',allow_pickle=True); names=[str(x) for x in z['feature_names']]; base=z['values']; fullnames=dag.FULL[:10]
 n0,v0=feat.base_features(allI,64); fullnames=dag.FULL[:10]
 cols=[n0.index(n) for n in fullnames]; Xtrain=np.c_[v0[:,cols],dag.bulge(allI)]; ytrain=ally
 n,v=feat.base_features(testI,64); Xtest=np.c_[v[:,[n.index(x) for x in fullnames]],dag.bulge(testI)]
 edges=[('H','A'),('H','L'),('G','Tu'),('G','Tl'),('Tu','U'),('Hb','Rv')]; p,P,support,params=dag.run(Xtrain,ytrain,Xtest,edges); Z,cuts=dag.disc(Xtrain); cm,cr,acc,f1,ll=metrics(testy,p,P)
 rows=[{'metric':'accuracy','value':acc},{'metric':'macro_f1','value':f1},{'metric':'log_loss','value':ll},{'metric':'n_test','value':len(testy)}]; cw(OUT/'summary.csv',rows); cw(OUT/'details/class_metrics.csv',cr); np.savetxt(OUT/'details/test_confusion.csv',cm,delimiter=',',fmt='%d'); np.savez_compressed(OUT/'details/predictions.npz',y=testy,pred=p,proba=P,features=Xtest,states=Z)
 # feature stats
 fs=[]
 for j,nm in enumerate(fullnames+['upper_lateral_bulge','lower_lateral_bulge']):
  x=Xtrain[:,j]; fs.append({'feature':nm,'mean':float(x.mean()),'std':float(x.std()),'min':float(x.min()),'max':float(x.max()),'q25':float(np.quantile(x,.25)),'median':float(np.median(x)),'q75':float(np.quantile(x,.75)),'unique':int(len(np.unique(x))),'zero_fraction':float(np.mean(x==0)),'nan_fraction':float(np.mean(~np.isfinite(x)))})
 cw(OUT/'details/feature_statistics.csv',fs)
 # state stats and collisions
 ss=[]; keys={};
 for i,nm in enumerate(fullnames+['U','L']):
  x=Z[:,i] if i<Z.shape[1] else np.zeros(len(ytrain),int); vals,cnt=np.unique(x,return_counts=True); ent=float(-np.sum((cnt/len(x))*np.log2(cnt/len(x))));
  for a,b in zip(vals,cnt):ss.append({'feature':nm,'state':int(a),'count':int(b),'fraction':float(b/len(x)),'entropy':ent})
 counts_by_key={}
 for row,y in zip(Z,ytrain):
  k=tuple(map(int,row)); counts_by_key.setdefault(k,np.zeros(10,int))[int(y)]+=1
 keys={k:set(np.flatnonzero(v)) for k,v in counts_by_key.items()}
 total=len(ytrain); cross=sum(1 for s in keys.values() if len(s)>1); lookup=sum(int(v.max()) for v in counts_by_key.values());
 cw(OUT/'details/state_statistics.csv',ss); cw(OUT/'details/collision_summary.csv',[{'n_samples':total,'n_unique_vectors':len(keys),'duplicate_fraction':1-len(keys)/total,'cross_class_vectors':cross,'cross_class_fraction':cross/len(keys),'lookup_accuracy':lookup/total}])
 # CPT raw support by node and parent configs; use states from Z, Y parent always
 S=['G','Tu','Tl','V','Ht','Hb','H','A','Rh','Rv','U','L']; idx={s:i for i,s in enumerate(S)}; parents={s:['Y'] for s in S}
 for a,b in edges: parents[b].append(a)
 cpt=[]
 for child in S:
  ps=parents[child][1:]; groups={}; zero=0; totalrows=0
  for r in range(total):
   key=tuple([int(ytrain[r])]+[int(Z[r,idx[x]]) for x in ps]); groups.setdefault(key,np.zeros(int(Z[:,idx[child]].max())+1,int));
   arr=groups[key]; st=int(Z[r,idx[child]]); 
   if st>=len(arr): groups[key]=np.pad(arr,(0,st-len(arr)+1)); arr=groups[key]
   arr[st]+=1
  for arr in groups.values(): totalrows+=len(arr); zero+=int(np.sum(arr==0))
  possible=10*max(1,np.prod([int(Z[:,idx[x]].max())+1 for x in ps],dtype=int)); cpt.append({'node':child,'parents':'Y'+(','+','.join(ps) if ps else ''),'observed_parent_configs':len(groups),'theoretical_parent_configs':int(possible),'unobserved_parent_configs':int(possible-len(groups)),'low_support_lt5':sum(int(a.sum()<5) for a in groups.values()),'zero_child_state_fraction':zero/max(totalrows,1),'independent_parameters':int(10*np.prod([int(Z[:,idx[x]].max())+1 for x in ps],dtype=int)*max(int(Z[:,idx[child]].max()),0))})
 cw(OUT/'details/cpt_sparsity.csv',cpt)
 cw(OUT/'details/error_pairs.csv',[{'true':int(a),'pred':int(b),'count':int(cm[a,b]),'rate_within_true':float(cm[a,b]/max(cm[a].sum(),1))} for a in range(10) for b in range(10) if a!=b and cm[a,b]>0])
 report=f'''# V0.2 Final Model Diagnostics\n\n## Final Model Snapshot\n\nD6b，H04 的 12 个特征，T=64，Q=4，hole_count=0/1/2+，alpha=1.0。训练使用完整 60,000 张官方训练集，评价使用 10,000 张官方测试集。DAG 额外边：{edges}。\n\n## Core Results\n\n- Test Accuracy: {acc:.4f}\n- Test Macro-F1: {f1:.4f}\n- Test Log Loss: {ll:.4f}\n\n## Diagnostic Scope\n\n本目录基于冻结模型的最终训练数据和官方测试预测进行特征、离散状态、collision、CPT 支持、分类错误统计。Collision 的 lookup accuracy 是训练数据内按完整离散向量查表的经验准确率，不是 BN 测试准确率上限。CPT 稀疏性使用平滑前计数；正式模型使用 alpha=1.0。统计关联不构成因果归因。\n\n详细结果见 `details/`。\n'''
 (OUT/'README.md').write_text(report,encoding='utf8')
if __name__=='__main__': main()



