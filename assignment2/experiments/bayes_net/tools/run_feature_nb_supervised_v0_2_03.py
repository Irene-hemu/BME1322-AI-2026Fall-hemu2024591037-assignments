from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]; SRC=ROOT/'experiments'/'bayes_net'/'v0_2'/'feature_pool_diagnostics'; OUT=ROOT/'experiments'/'bayes_net'/'v0_2'/'feature_nb_supervised'; OUT.mkdir(parents=True,exist_ok=True)

def folds(y,seed=2024591037):
    rng=np.random.default_rng(seed); out=[[] for _ in range(3)]
    for c in range(10):
        ix=np.flatnonzero(y==c); rng.shuffle(ix)
        for k,p in enumerate(np.array_split(ix,3)):out[k].extend(p.tolist())
    return [np.array(sorted(x)) for x in out]
def mi(z,y,q):
    tab=np.zeros((q,10),float)
    for a,b in zip(z,y):tab[min(int(a),q-1),b]+=1
    p=tab/tab.sum(); px=p.sum(1,keepdims=True); py=p.sum(0,keepdims=True); nz=p>0
    return float(np.sum(p[nz]*np.log2(p[nz]/(px@py)[nz])))
def entropy(y):
    n=len(y); c=np.bincount(y,minlength=10); p=c[c>0]/n; return float(-np.sum(p*np.log2(p)))
def best_cut(x,y,lo,hi,min_n):
    cand=np.unique(np.quantile(x,np.linspace(.05,.95,19))); best=None; h0=entropy(y)
    for c in cand:
        z=x<=c; nl=int(z.sum()); nr=len(x)-nl
        if nl<min_n or nr<min_n:continue
        gain=h0-(nl*entropy(y[z])+nr*entropy(y[~z]))/len(y)
        if best is None or gain>best[0]:best=(gain,float(c))
    return best
def supervised_edges(x,y,q):
    edges=[]; lo,hi=0,len(x)
    # recursive selection on current intervals; candidates are deterministic finite quantiles.
    for _ in range(q-1):
        best=None
        for a,b in ([(-np.inf,np.inf)] if not edges else []): pass
        cuts=sorted(edges); bounds=[-np.inf]+cuts+[np.inf]
        for l,r in zip(bounds[:-1],bounds[1:]):
            mask=(x>l)&(x<=r); n=int(mask.sum());
            if n==0:continue
            b=best_cut(x[mask],y[mask],0,n,max(1,int(.05*len(x))))
            if b:
                # translate local cut to original value (best_cut already uses values)
                if best is None or b[0]>best[0]:best=(b[0],b[1])
        if best is None:break
        edges.append(best[1])
    return np.array(sorted(set(edges)))
def quant_edges(x,q):return np.unique(np.quantile(x,np.linspace(0,1,q+1)[1:-1]))
def fit_predict(train_x,train_y,val_x,q,method,names):
    Ztr=np.zeros_like(train_x,dtype=int); Zv=np.zeros_like(val_x,dtype=int); cuts={}
    for j,n in enumerate(names):
        if n in ('hole_count',):
            # preserve natural categorical semantics; cap only at observed maximum
            cp=np.arange(max(0,int(train_x[:,j].max())))+.5
        else:
            cp=quant_edges(train_x[:,j],q) if method=='quantile' else supervised_edges(train_x[:,j],train_y,q)
        cuts[n]=cp.tolist(); Ztr[:,j]=np.digitize(train_x[:,j],cp); Zv[:,j]=np.digitize(val_x[:,j],cp)
    k=int(max(Ztr.max(initial=0),Zv.max(initial=0))+1); counts=np.ones((len(names),10,k));
    for j in range(len(names)):
        for c in range(10): counts[j,c,:]+=np.bincount(Ztr[train_y==c,j],minlength=k)
    probs=counts/counts.sum(2,keepdims=True); prior=(np.bincount(train_y,minlength=10)+1)/(len(train_y)+10)
    scores=np.tile(np.log(prior),(len(val_x),1))
    for j in range(len(names)):
        for c in range(10):scores[:,c]+=np.log(probs[j,c,Zv[:,j]])
    s=scores-scores.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); return np.argmax(scores,1),p,cuts,Ztr
def metrics(y,p,proba):
    cm=np.zeros((10,10),int)
    for a,b in zip(y,p):cm[a,b]+=1
    f=[]; rec=[]
    for c in range(10):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c].sum()-tp; pr=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0; rec.append(r); f.append(2*pr*r/(pr+r) if pr+r else 0)
    return float(np.mean(p==y)),float(np.mean(f)),float(-np.mean(np.log(np.clip(proba[np.arange(len(y)),y],1e-300,1)))),rec,cm
def main():
    z=np.load(SRC/'feature_matrix.npz',allow_pickle=True); X=z['values']; y=z['labels'].astype(int); all_names=[str(a) for a in z['feature_names']]; ix={n:i for i,n in enumerate(all_names)}
    combos={
      'spatial':['z3x3_11_density','z3x3_12_density','z3x3_13_density','z3x3_21_density','z3x3_22_density','z3x3_23_density','aspect_ratio','horizontal_centroid','vertical_centroid'],
      'structure':['global_horizontal_gradient_share','upper_horizontal_gradient_share','lower_horizontal_gradient_share','vertical_runs_middle','horizontal_runs_top','horizontal_runs_bottom','hole_count','largest_hole_bbox_ratio','longest_horizontal_run','longest_vertical_run'],
      'mixed':['z3x3_22_density','z3x3_13_density','aspect_ratio','upper_horizontal_gradient_share','lower_horizontal_gradient_share','hole_count','largest_hole_bbox_ratio','vertical_runs_middle','longest_vertical_run']}
    for k,v in combos.items():assert all(n in ix for n in v),(k,[n for n in v if n not in ix])
    config={'protocol':'fixed 54k, same stratified 3 folds, seed 2024591037','combos':combos,'methods':['quantile','supervised_entropy'],'q_values':[2,3,4],'alpha':1.0,'min_state_fraction':.05,'validation_used':False,'dag_changed':False}; (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    rows=[]; fold_rows=[]; cms={}; cut_records=[]; fs=folds(y)
    for cname,names in combos.items():
      cols=[ix[n] for n in names]
      for method in ('quantile','supervised'):
       for q in (2,3,4):
        oof=np.zeros(len(y),int); op=np.zeros((len(y),10)); state_min=[]
        for f,val in enumerate(fs):
            tr=np.setdiff1d(np.arange(len(y)),val); pred,proba,cuts,Ztr=fit_predict(X[tr][:,cols],y[tr],X[val][:,cols],q, 'quantile' if method=='quantile' else 'supervised',names); oof[val]=pred; op[val]=proba; state_min.append(int(np.bincount(Ztr.ravel()).min())); cut_records.append({'experiment':f'{cname}_{method}_Q{q}','fold':f,'cutpoints':json.dumps(cuts,ensure_ascii=False)})
            m=metrics(y[val],pred,proba); fold_rows.append({'experiment':f'{cname}_{method}_Q{q}','fold':f,'accuracy':m[0],'macro_f1':m[1],'log_loss':m[2],'min_state_count':state_min[-1]})
        m=metrics(y,oof,op); name=f'{cname}_{method}_Q{q}'; rows.append({'experiment':name,'accuracy':m[0],'macro_f1':m[1],'log_loss':m[2],**{f'recall_{c}':m[3][c] for c in range(10)},'min_state_count':min(state_min)}); np.savetxt(OUT/f'confusion_{name}.csv',m[4],delimiter=',',fmt='%d'); cms[name]=m[4].tolist()
    csvw(OUT/'metrics_oof.csv',rows); csvw(OUT/'fold_metrics.csv',fold_rows); csvw(OUT/'cutpoints.csv',cut_records)
    base=json.loads((ROOT/'experiments'/'bayes_net'/'failure_analysis_v0_1'/'summary.json').read_text(encoding='utf8'))
    summary={'status':'completed','best_by_macro_f1':max(rows,key=lambda r:r['macro_f1']),'v0_1_feature_nb_reference':base['metrics'].get('D0'),'v0_1_bn_reference':base['metrics'].get('D1'),'experiments':len(rows),'oof_complete':True,'note':'Feature combinations fixed before evaluation; no combination search.'}; (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
def csvw(p,rows):
    with open(p,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
