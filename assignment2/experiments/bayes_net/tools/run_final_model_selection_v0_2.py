import importlib.util,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/'assignment2-data/assignment2-data/mnist'; OUT=ROOT/'experiments/bayes_net/v0_2/final_model_selection'; OUT.mkdir(parents=True,exist_ok=True)
def loadmod(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
dag=loadmod(ROOT/'experiments/bayes_net/tools/run_dag_structure_study_v0_2_05.py','dag'); feat=loadmod(ROOT/'experiments/bayes_net/tools/run_feature_pool_diagnostics_v0_2_02.py','feat')
def csvw(p,rows):
 with open(p,'w',newline='',encoding='utf8')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(y,p,P):
 cm=np.zeros((10,10),int)
 for a,b in zip(y,p):cm[a,b]+=1
 rec=[];f1=[]
 for c in range(10):
  t=cm[c,c];pr=t/(cm[:,c].sum()or 1);r=t/(cm[c].sum()or 1);rec.append(r);f1.append(2*pr*r/(pr+r)if pr+r else 0)
 return {'accuracy':float(np.mean(p==y)),'macro_f1':float(np.mean(f1)),'log_loss':float(-np.mean(np.log(np.clip(P[np.arange(len(y)),y],1e-300,1)))),'recall':rec},cm
def makeX(images):
 n,v=feat.base_features(images,64);cols=[n.index(x) for x in dag.FULL[:10]];return np.c_[v[:,cols],dag.bulge(images)]
def main():
 allI=dag._read_idx(DATA/'train-images-idx3-ubyte.gz');ally=dag._read_idx(DATA/'train-labels-idx1-ubyte.gz').astype(int);tridx=np.load(DATA/'splits/train_indices.npy');vaidx=np.load(DATA/'splits/validation_indices.npy');zz=np.load(ROOT/'experiments/bayes_net/v0_2/feature_pool_diagnostics/feature_matrix.npz',allow_pickle=True);fn=list(zz['feature_names']);Xtr=np.c_[zz['values'][:,[fn.index(n) for n in dag.FULL[:10]]],dag.bulge(allI[tridx])];ytr=ally[tridx];Xva=makeX(allI[vaidx]);yva=ally[vaidx];
 N=dag.N; S=['G','Tu','Tl','V','Ht','Hb','H','A','Rh','Rv','U','L']; E={'H04_Feature_NB':[],'D2d':[('G','Tu'),('G','Tl')],'D4b':[('H','A'),('H','L'),('G','Tu'),('G','Tl')],'D6b':[('H','A'),('H','L'),('G','Tu'),('G','Tl'),('Tu','U'),('Hb','Rv')],'D8a':[('H','A'),('H','L'),('G','Tu'),('G','Tl'),('Tu','U'),('V','Ht'),('Ht','Rh'),('Hb','Rv')]}; cols=list(range(12)); rows=[]
 for name,e in E.items():
  p,P,_,pa=dag.run(Xtr[:,cols],ytr,Xva[:,cols],e);m,cm=metrics(yva,p,P);rows.append({'model':name,'fit':'54k_train','n_features':12,'extra_edges':len(e),**{k:v for k,v in m.items() if k!='recall'},'recall_json':json.dumps(m['recall'])});np.savetxt(OUT/f'validation_confusion_{name}.csv',cm,delimiter=',',fmt='%d')
 csvw(OUT/'validation_metrics.csv',rows);best=max(rows,key=lambda x:x['macro_f1']);
 Xfull=np.empty((60000,12));Xfull[tridx]=Xtr;Xfull[vaidx]=Xva;testI=dag._read_idx(DATA/'t10k-images-idx3-ubyte.gz');testy=dag._read_idx(DATA/'t10k-labels-idx1-ubyte.gz').astype(int);Xt=makeX(testI);testrows=[]
 for name,e in E.items():
  p,P,_,pa=dag.run(Xfull,ally,Xt,e);m,cm=metrics(testy,p,P);testrows.append({'model':name,'fit':'60k_train','n_features':12,'extra_edges':len(e),**{k:v for k,v in m.items() if k!='recall'},'recall_json':json.dumps(m['recall'])});np.savetxt(OUT/f'test_confusion_{name}.csv',cm,delimiter=',',fmt='%d')
 csvw(OUT/'test_metrics.csv',testrows);(OUT/'config.json').write_text(json.dumps({'candidates':E,'q':4,'alpha':1.0,'hole_count_states':['0','1','2+'],'train_split':'54000/6000 stratified seed 2024591037','final_fit':'60000 official train','test':'10000 official test'},ensure_ascii=False,indent=2),encoding='utf8');(OUT/'summary.json').write_text(json.dumps({'validation_best':best,'validation_all':rows,'test_all':testrows,'selection_rule':'validation Macro-F1 with complexity and interpretability review'},ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'validation_best':best,'test':testrows},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
