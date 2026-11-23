from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,r2_score,mean_absolute_error,mean_squared_error
ROOT=Path(__file__).resolve().parent
DATA=next(p.parent for p in ROOT.glob('assignment4-data/**/heart_cleveland.csv'))
DF=pd.read_csv(DATA/'heart_cleveland.csv')
X=DF.drop(columns='num'); Y=DF.num.to_numpy()
FOLDS=json.loads((DATA/'splits.json').read_text())['cleveland']['folds']
CV=[(np.setdiff1d(np.arange(len(Y)),t),np.array(t)) for t in FOLDS]
assert sorted(sum(FOLDS,[]))==list(range(len(Y)))
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def pipeline(model,scale=True,degree=None):
    steps=[('impute',SimpleImputer(strategy='median'))]
    if scale: steps.append(('scale',StandardScaler()))
    if degree: steps.extend([('poly',PolynomialFeatures(degree,include_bias=False)),('poly_scale',StandardScaler())])
    return Pipeline(steps+[('model',model)])
def evaluate(model,kind='cls',scale=True,x=None,degree=None,cv=None):
    x=X if x is None else x; y=(Y>0).astype(int) if kind=='cls' else Y
    rows=[]; predictions=[]
    for fold,(tr,te) in enumerate(CV if cv is None else cv):
        p=pipeline(model,scale,degree); p.fit(x.iloc[tr],y[tr]); pred=p.predict(x.iloc[te]); train=p.predict(x.iloc[tr]); r={'fold':fold}
        if kind=='cls':
            score=p.decision_function(x.iloc[te]); ts=p.decision_function(x.iloc[tr])
            r.update(accuracy=accuracy_score(y[te],pred),precision=precision_score(y[te],pred,zero_division=0),recall=recall_score(y[te],pred),f1=f1_score(y[te],pred),auc=roc_auc_score(y[te],score),train_auc=roc_auc_score(y[tr],ts),hard_auc=roc_auc_score(y[te],pred))
            r.update(precision_negative=precision_score(y[te],pred,pos_label=0,zero_division=0),recall_negative=recall_score(y[te],pred,pos_label=0),f1_negative=f1_score(y[te],pred,pos_label=0))
        else:
            score=pred; r.update(r2=r2_score(y[te],pred),mae=mean_absolute_error(y[te],pred),mse=mean_squared_error(y[te],pred),train_r2=r2_score(y[tr],train))
            if hasattr(p[-1],'tree_'):
                tree=p[-1].tree_; leaves=tree.children_left==-1
                r.update(leaves=p[-1].get_n_leaves(),depth=p[-1].get_depth(),leaf_samples=float(tree.n_node_samples[leaves].mean()))
        rows.append(r)
        predictions.extend({'fold':fold,'row':int(i),'truth':float(y[i]),'prediction':float(pr),'score':float(sc)} for i,pr,sc in zip(te,pred,score))
    frame=pd.DataFrame(rows); summary=frame.drop(columns='fold').mean().to_dict()
    if kind=='reg': summary['rmse']=float(np.sqrt(summary['mse']))
    return summary,frame,pd.DataFrame(predictions)
def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
