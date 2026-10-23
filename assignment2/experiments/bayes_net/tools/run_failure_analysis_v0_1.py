"""Three-fold OOF failure analysis for Pixel-NB, feature-NB, and D1."""
from __future__ import annotations
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/'assignment2-data/assignment2-data/mnist'; CACHE=ROOT/'experiments/bayes_net/v0_1/feature_diagnostics_v0_1'; OUT=ROOT/'experiments/bayes_net/v0_1/failure_analysis_v0_1'; FIG=OUT/'visualizations'; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(DATA))
from mnist_loader import _read_idx
from naive_bayes import NaiveBayesClassifier
from bayes_net import BayesNetClassifier
from bayes_net_features import FEATURE_NAMES, FeatureDiscretizer

def qconfig(values):
    cfg={}
    for j,n in enumerate(FEATURE_NAMES[:9]): cfg[n]={'kind':'continuous','cutpoints':np.quantile(values[:,j],[1/3,2/3]).tolist(),'n_states':3}
    cfg['hole_count']={'kind':'categorical','n_states':3,'states':['0','1','2_or_more']}; return cfg
def metrics(y,p,proba):
    cm=np.zeros((10,10),int)
    for a,b in zip(y,p): cm[a,b]+=1
    vals=[]
    for c in range(10):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp; pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0; vals.append((pr,rc,2*pr*rc/(pr+rc) if pr+rc else 0))
    return float(np.mean(p==y)),float(np.mean([v[0] for v in vals])),float(np.mean([v[1] for v in vals])),float(np.mean([v[2] for v in vals])),float(-np.mean(np.log(np.clip(proba[np.arange(len(y)),y],1e-300,1)))),cm
def folds(y,seed=2024591037):
    rng=np.random.default_rng(seed); out=[[] for _ in range(3)]
    for c in range(10):
        ix=np.flatnonzero(y==c); rng.shuffle(ix)
        for k,part in enumerate(np.array_split(ix,3)): out[k].extend(part.tolist())
    return [np.array(sorted(x),int) for x in out]
def save_matrix(path,cm): np.savetxt(path,cm,delimiter=',',fmt='%d')
def main():
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    train_idx=np.load(DATA/'splits/train_indices.npy'); all_images=_read_idx(DATA/'train-images-idx3-ubyte.gz'); all_labels=_read_idx(DATA/'train-labels-idx1-ubyte.gz').astype(int); images=all_images[train_idx]; y=all_labels[train_idx]
    z=np.load(CACHE/'feature_arrays.npz'); continuous=z['continuous_train']; assert len(y)==54000 and continuous.shape==(54000,10)
    fold_sets=folds(y); oof={m:np.full(len(y),-1,int) for m in ['Pixel-NB','D0','D1']}; probs={m:np.zeros((len(y),10)) for m in oof}; oof_disc=np.zeros((len(y),10),int); fold_rows=[]
    for k,val in enumerate(fold_sets):
        train=np.setdiff1d(np.arange(len(y)),val); cfg=qconfig(continuous[train]); disc_train=FeatureDiscretizer(cfg).transform(continuous[train]); disc_val=FeatureDiscretizer(cfg).transform(continuous[val]); oof_disc[val]=disc_val
        models=[('Pixel-NB',NaiveBayesClassifier(alpha=.01,threshold=64.0),images[train],images[val]),('D0',BayesNetClassifier(alpha=1.0,dag='D0'),disc_train,disc_val),('D1',BayesNetClassifier(alpha=1.0,dag='D1'),disc_train,disc_val)]
        for name,model,xtr,xv in models:
            if name == 'Pixel-NB': model.fit(xtr,y[train])
            else: model.fit_discrete(xtr,y[train])
            pred=model.predict(xv); proba=model.predict_proba(xv); oof[name][val]=pred; probs[name][val]=proba
            fold_rows.append([k,name,len(train),len(val),*metrics(y[val],pred,proba)[:5]])
    with (OUT/'oof_predictions.npz').open('wb') as f: np.savez_compressed(f,original_index=train_idx,y=y,discrete_oof=oof_disc,**{n+'_pred':oof[n] for n in oof},**{n+'_proba':probs[n] for n in probs})
    metrics_rows=[]; cms={}
    for name in oof:
        m=metrics(y,oof[name],probs[name]); cms[name]=m[-1]; metrics_rows.append([name,*m[:5]])
        save_matrix(OUT/f'confusion_matrix_{name.replace("-","_")}.csv',m[-1])
    with (OUT/'metrics_oof.csv').open('w',newline='',encoding='utf-8') as f: w=csv.writer(f); w.writerow(['model','accuracy','macro_precision','macro_recall','macro_f1','log_loss']); w.writerows(metrics_rows)
    with (OUT/'fold_metrics.csv').open('w',newline='',encoding='utf-8') as f: w=csv.writer(f); w.writerow(['fold','model','train_n','val_n','accuracy','macro_precision','macro_recall','macro_f1','log_loss']); w.writerows(fold_rows)
    pairs=Counter((int(a),int(b)) for a,b in zip(y,oof['D1']) if a!=b); with_pairs=[]
    for (a,b),n in pairs.most_common(): with_pairs.append([a,b,n,n/len(y)])
    with (OUT/'error_pairs.csv').open('w',newline='',encoding='utf-8') as f: w=csv.writer(f); w.writerow(['true_digit','pred_digit','count','fraction_of_all_samples']); w.writerows(with_pairs)
    keys=[tuple(row) for row in oof_disc.tolist()]; collision=defaultdict(list)
    for i,key in enumerate(keys): collision[key].append(i)
    multi=[(key,ix) for key,ix in collision.items() if len(set(y[ix]))>1]; multi_n=sum(len(ix) for _,ix in multi); majority=sum(max(Counter(y[ix]).values()) for ix in collision.values());
    with (OUT/'feature_collisions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['feature_state_key','sample_count','class_count','class_counts','cross_class','majority_count']);
        for key,ix in sorted(collision.items(),key=lambda t:len(t[1]),reverse=True)[:2000]:
            cc=dict(Counter(map(int,y[ix]))); w.writerow([' '.join(map(str,key)),len(ix),len(cc),json.dumps(cc),len(cc)>1,max(cc.values())])
    case_rows=[]; candidate=[]
    for i in range(len(y)):
        a=int(y[i]); pp=[int(oof[m][i]) for m in ['Pixel-NB','D0','D1']]
        typ=''
        if pp[0]==a and pp[2]!=a and pp[1]!=a: typ='pixel_correct_feature_bn_wrong'
        elif pp[1]!=a and pp[2]==a: typ='d0_wrong_d1_correct'
        elif pp[1]!=a and pp[2]!=a and pp[1]==pp[2]: typ='d0_d1_same_wrong'
        elif pp[2]!=a and probs['D1'][i,pp[2]]>=.75: typ='d1_high_confidence_wrong'
        if typ: candidate.append((i,typ))
    for i,typ in candidate[:100]: case_rows.append([i,int(train_idx[i]),typ,int(y[i]),*[int(oof[m][i]) for m in ['Pixel-NB','D0','D1']],float(probs['D1'][i,oof['D1'][i]]),*continuous[i].tolist(),*oof_disc[i].tolist()])
    with (OUT/'sample_cases.csv').open('w',newline='',encoding='utf-8') as f: w=csv.writer(f); w.writerow(['local_index','original_train_index','case_type','true','pixel_pred','d0_pred','d1_pred','d1_pred_prob',*[n+'_continuous' for n in FEATURE_NAMES],*[n+'_state' for n in FEATURE_NAMES]]); w.writerows(case_rows)
    for name,cm in cms.items():
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues'); ax.set_title(name); ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_xticks(range(10)); ax.set_yticks(range(10)); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(FIG/f'confusion_{name.replace("-","_")}.png',dpi=150); plt.close(fig)
    for i,typ in candidate[:12]:
        fig,ax=plt.subplots(figsize=(2.6,2.8)); ax.imshow(images[i],cmap='gray'); ax.axis('off'); ax.set_title(f'{typ}\ny={y[i]} P/D0/D1={oof["Pixel-NB"][i]}/{oof["D0"][i]}/{oof["D1"][i]}'); fig.tight_layout(); fig.savefig(FIG/f'case_{i}_{typ}.png',dpi=160); plt.close(fig)
    collision_examples=[]
    for key,ix in sorted(multi,key=lambda t:len(t[1]),reverse=True)[:4]:
        chosen=[]
        for digit in sorted(set(y[ix])):
            chosen.append(ix[np.flatnonzero(y[ix]==digit)[0]])
        collision_examples.append([key,chosen])
        fig,axes=plt.subplots(1,len(chosen),figsize=(2.4*len(chosen),3))
        axes=np.atleast_1d(axes)
        for ax,ind in zip(axes,chosen): ax.imshow(images[ind],cmap='gray'); ax.axis('off'); ax.set_title(f'y={y[ind]}\nkey={key}')
        fig.tight_layout(); fig.savefig(FIG/f'collision_{"_".join(map(str,key))}.png',dpi=160); plt.close(fig)
    cfg_full=json.loads((CACHE/'feature_config.json').read_text(encoding='utf-8'))['features']; disc_rows=[]
    for j,name in enumerate(FEATURE_NAMES[:9]):
        cuts=cfg_full[name]['cutpoints']
        for cut in cuts:
            near=np.abs(continuous[:,j]-cut)<=0.01*max(float(np.ptp(continuous[:,j])),1e-12)
            disc_rows.append([name,cut,int(near.sum()),float(near.mean()),float(np.mean(oof_disc[near,j]==0)),float(np.mean(oof_disc[near,j]==1)),float(np.mean(oof_disc[near,j]==2))])
    with (OUT/'discretization_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['feature','full_cache_reference_cutpoint','near_count','near_fraction','state0_fraction','state1_fraction','state2_fraction']); w.writerows(disc_rows)
    report={'status':'completed','protocol':{'folds':3,'seed':2024591037,'train_samples':54000,'validation_used':False,'official_test_used':False,'thresholds_fit_per_fold':True,'models':['Pixel-NB','D0','D1']},'metrics':{r[0]:dict(zip(['accuracy','macro_precision','macro_recall','macro_f1','log_loss'],r[1:])) for r in metrics_rows},'collision':{'unique_feature_vectors':len(collision),'multi_class_vectors':len(multi),'cross_class_sample_fraction':multi_n/len(y),'majority_vote_empirical_accuracy':majority/len(y),'collision_examples':len(collision_examples)},'case_counts':dict(Counter(t for _,t in candidate)),'checks':{'oof_complete':bool(all(np.all(v>=0) for v in oof.values())),'class_counts':np.bincount(y,minlength=10).tolist(),'d0_d1_models_reused':True},'limitations':['Pixel-NB log loss is not directly comparable to feature-model log loss because the input representation and smoothing differ','discretization diagnostic cutpoints are descriptive references; no new thresholds were selected']}
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'README.md').write_text('# Failure analysis V0.1\n\n三折 OOF 失败分析。每折训练部分独立拟合手工特征三分位数阈值和 CPT；Pixel-NB 使用 threshold=64、alpha=0.01。未使用官方测试集，未进行优化。运行：`python experiments\\bayes_net\\tools\\run_failure_analysis_v0_1.py`。',encoding='utf-8')
if __name__=='__main__': main()
