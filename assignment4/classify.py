"""SVM 双核扫描、参数机制诊断与热力图。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from common import *
CS=[0.01,0.1,1,10,100]
GAMMAS=['scale',0.01,0.1,1]
def diagnostics():
    """用间隔损失、对偶系数和核值检查参数作用机制。"""
    from sklearn.metrics.pairwise import rbf_kernel
    rows = []
    settings = [('linear', c, 'scale') for c in CS]
    settings += [('rbf', 1, g) for g in GAMMAS]
    for kernel, c, gamma in settings:
        for fold, (tr, te) in enumerate(CV):
            p = pipeline(SVC(kernel=kernel, C=c, gamma=gamma))
            y = (Y > 0).astype(int)
            p.fit(X.iloc[tr], y[tr])
            model = p[-1]
            train_score = p.decision_function(X.iloc[tr])
            score = p.decision_function(X.iloc[te])
            hinge = np.maximum(0, 1 - (2*y[tr]-1)*train_score)
            row = dict(kernel=kernel, C=c, gamma=gamma, fold=fold,
                       train_auc=roc_auc_score(y[tr], train_score),
                       auc=roc_auc_score(y[te], score), hinge_mean=float(hinge.mean()),
                       train_accuracy=accuracy_score(y[tr], p.predict(X.iloc[tr])),
                       support_fraction=len(model.support_)/len(tr),
                       bound_fraction=float(np.isclose(np.abs(model.dual_coef_[0]), c,
                                                       rtol=1e-5, atol=1e-8).sum()/len(tr)))
            if kernel == 'linear':
                row['weight_norm'] = float(np.linalg.norm(model.coef_))
            else:
                xx = p[:-1].transform(X.iloc[tr])
                xt = p[:-1].transform(X.iloc[te])
                gram = rbf_kernel(xx, gamma=model._gamma)
                off_diagonal = gram[~np.eye(len(tr), dtype=bool)]
                row['median_off_diagonal_kernel'] = float(np.median(off_diagonal))
                row['mean_nearest_test_kernel'] = float(rbf_kernel(xt, xx, gamma=model._gamma).max(axis=1).mean())
            rows.append(row)
    save('svm_diagnostics', rows)


def plot_results():
    fig = ROOT / 'figures'
    fig.mkdir(exist_ok=True)
    c=pd.read_csv(OUT/'classification_scan.csv')
    grid=c[c.kernel=='rbf'].pivot(index='C',columns='gamma',values='auc')[['scale','0.01','0.1','1']]
    plt.figure(figsize=(6,3.6));plt.imshow(grid,aspect='auto',vmin=.80,vmax=.92,cmap='viridis')
    plt.xticks(range(len(grid.columns)),grid.columns);plt.yticks(range(len(grid)),grid.index)
    for i in range(len(grid)):
        for j in range(len(grid.columns)):
            plt.text(j,i,f'{grid.iloc[i,j]:.3f}',ha='center',va='center',fontsize=10,
                     color='white' if grid.iloc[i,j]<.85 else 'black')
    plt.xlabel('gamma');plt.ylabel('C');plt.colorbar(label='CV AUC')
    plt.tight_layout();plt.savefig(fig/'rbf_grid.png',dpi=180);plt.close()
    _,_,p=evaluate(SVC(C=.01,gamma=.01));save('low_c_scores',[dict(min_score=p.score.min(),max_score=p.score.max(),positive_predictions=int(p.prediction.sum()),n=len(p))])

def run():
    rows=[]
    for kernel in ['linear','rbf']:
        for c in CS:
            for g in GAMMAS if kernel=='rbf' else ['scale']:
                s,_,_=evaluate(SVC(C=c,kernel=kernel,gamma=g))
                rows.append(dict(kernel=kernel,C=c,gamma=g,**s))
    save('classification_scan',rows)
    diagnostics()
    plot_results()
    return rows
if __name__=='__main__': run()
