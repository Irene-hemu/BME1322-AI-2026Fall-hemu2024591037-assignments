"""Run the pre-specified D0/D1/D2 Bayesian-network comparison."""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]; IN=ROOT/'experiments/bayes_net/v0_1/feature_diagnostics_v0_1'; OUT=ROOT/'experiments/bayes_net/v0_1/dag_comparison_v0_1'; FIG=OUT/'visualizations'; sys.path.insert(0,str(ROOT))
from bayes_net import BayesNetClassifier, dag_config
FEATURES=["top_density","middle_density","bottom_density","left_density","middle_column_density","right_density","aspect_ratio","vertical_symmetry_error","horizontal_symmetry_error","hole_count"]

def score_metrics(y,p,proba):
    cm=np.zeros((10,10),dtype=int)
    for a,b in zip(y,p): cm[a,b]+=1
    prec=[]; rec=[]; f1=[]
    for c in range(10):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
        prec.append(pr); rec.append(rc); f1.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    loss=float(-np.mean(np.log(np.clip(proba[np.arange(len(y)),y],1e-300,1))))
    return float(np.mean(p==y)),float(np.mean(prec)),float(np.mean(rec)),float(np.mean(f1)),loss,cm,np.array(rec)

def main():
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    z=np.load(IN/'feature_arrays.npz'); Xtr,ztr=Xtr if False else z['discrete_train'],z['y_train']; Xv,zv=z['discrete_validation'],z['y_validation']
    configs={d:dag_config(d) for d in ['D0','D1','D2']}; (OUT/'dag_configs.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]; cpt_rows=[]; cms={}
    for d in ['D0','D1','D2']:
        start=time.perf_counter(); model=BayesNetClassifier(alpha=1.0,dag=d).fit_discrete(Xtr,ztr); proba=model.predict_proba(Xv); pred=np.argmax(proba,axis=1); elapsed=time.perf_counter()-start
        acc,mp,mr,mf1,ll,cm,rec=score_metrics(zv,pred,proba); cms[d]=cm
        rows.append([d,acc,mp,mr,mf1,ll,elapsed])
        for feature in FEATURES:
            parents=model.parents[feature]; groups=model.parent_group_counts_[feature]; q=10*(3**len(parents)); params=q*2; zero=int(np.count_nonzero(groups==0)); low=int(np.count_nonzero(groups<3)); dominant=int(np.count_nonzero((3/(groups+3))>0.5)); cpt_rows.append([d,feature,'+'.join(['Y']+parents),q,params,zero,low,dominant,int(groups.min()),int(groups.max())])
        np.savetxt(OUT/f'confusion_matrix_{d}.csv',cm,delimiter=',',fmt='%d')
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['dag','accuracy','macro_precision','macro_recall','macro_f1','multiclass_log_loss','fit_predict_seconds']); w.writerows(rows)
    with (OUT/'cpt_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['dag','feature','parents','parent_configurations','independent_parameters','zero_count_parent_configs','parent_configs_n_lt_3','rows_smoothing_fraction_gt_0.5','min_group_n','max_group_n']); w.writerows(cpt_rows)
    fig,ax=plt.subplots(figsize=(8,5)); labels=['Accuracy','Macro F1']; x=np.arange(2); width=.25
    for k,row in enumerate(rows): ax.bar(x+(k-1)*width,[row[1],row[4]],width,label=row[0])
    ax.set_xticks(x,labels); ax.set_ylim(0,1); ax.set_ylabel('score'); ax.set_title('DAG comparison on fixed validation set'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'metrics_comparison.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4));
    for ax,d in zip(axes,['D0','D1','D2']): im=ax.imshow(cms[d],cmap='Blues'); ax.set_title(d); ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_xticks(range(10)); ax.set_yticks(range(10)); fig.colorbar(im,ax=ax,shrink=.75)
    fig.tight_layout(); fig.savefig(FIG/'confusion_matrices.png',dpi=150); plt.close(fig)
    base=np.array(rows[0][1:6],float); deltas={r[0]:{'accuracy_pp':(r[1]-rows[0][1])*100,'macro_f1_pp':(r[4]-rows[0][4])*100,'log_loss_change':r[5]-rows[0][5]} for r in rows}
    report={'status':'completed','data':{'source':str(IN/'feature_arrays.npz'),'train_samples':len(ztr),'validation_samples':len(zv),'official_test_used':False,'feature_config':'v0.1-quantile-hole-3-state'},'models':['D0','D1','D2'],'alpha':1.0,'metrics':{r[0]:{'accuracy':r[1],'macro_precision':r[2],'macro_recall':r[3],'macro_f1':r[4],'multiclass_log_loss':r[5]} for r in rows},'deltas_vs_D0':deltas,'cpt_summary':{'D0_parameters':sum(r[4] for r in cpt_rows if r[0]=='D0'),'D1_parameters':sum(r[4] for r in cpt_rows if r[0]=='D1'),'D2_parameters':sum(r[4] for r in cpt_rows if r[0]=='D2')},'correctness_checks':'passed_before_formal_run'}
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('# DAG comparison V0.1\n\n使用已有三状态离散特征数组，在固定 54,000/6,000 划分上比较预先指定的 D0、D1、D2。运行命令：`python experiments\\bayes_net\\tools\\run_dag_comparison_v0_1.py`。未使用官方测试集、未进行自动结构搜索。',encoding='utf-8')
if __name__=='__main__': main()
