import importlib.util, numpy as np
p='experiments/bayes_net/tools/run_dag_structure_study_v0_2_05.py';s=importlib.util.spec_from_file_location('d',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
z=np.load(m.SRC/'feature_matrix.npz',allow_pickle=True);base=z['values'];y=z['labels'].astype(int);I=m._read_idx(m.DATA/'train-images-idx3-ubyte.gz')[z['sample_index']];fn=list(z['feature_names']);X=np.c_[base[:,[fn.index(n) for n in m.FULL[:10]]],m.bulge(I)];val=m.folds(y)[0];tr=np.setdiff1d(np.arange(len(y)),val);Z,_=m.disc(X[tr]);names=m.N
print('states',[(n,int(Z[:,j].max()+1),int(np.unique(Z[:,j]).size)) for j,n in enumerate(names)])
for label,edges in [('D0',[]),('D2b',[('H','A'),('H','L')])]:
 par={n:[] for n in names}
 for a,b in edges:par[b]=[a]
 total=9;print(label)
 for j,n in enumerate(names):
  pj=names.index(par[n][0]) if par[n] else None;k=int(Z[:,j].max()+1);pk=int(Z[:,pj].max()+1) if pj is not None else 1;groups=np.array([[np.sum((y[tr]==c)&((Z[:,pj]==q) if pj is not None else True)) for q in range(pk)] for c in range(10)]); print(n,(10,pk,k),10*pk*k,10*pk*(k-1),int((groups<10).sum()));total+=10*pk*(k-1)
 print('total_independent_including_prior',total)
