"""回归树与正则化扫描、叶节点诊断及剪枝结构图。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.linear_model import Ridge,Lasso
from common import *
ALPHAS=[0.01,0.1,1,10,100,1000]
def pruning_scan(quantiles):
    """每折只生成一次剪枝路径，按相同分位点比较树的复杂度。"""
    paths = []
    for tr, _ in CV:
        xx = SimpleImputer(strategy='median').fit_transform(X.iloc[tr])
        paths.append(DecisionTreeRegressor(random_state=42)
                     .cost_complexity_pruning_path(xx, Y[tr]).ccp_alphas)
    summaries, details = [], []
    for q in quantiles:
        folds = []
        for fold, ((tr, te), path) in enumerate(zip(CV, paths)):
            alpha = float(np.quantile(path, q))
            s, _, _ = evaluate(DecisionTreeRegressor(ccp_alpha=alpha, random_state=42),
                               'reg', False, cv=[(tr, te)])
            folds.append(dict(alpha=alpha, **s))
            details.append(dict(quantile=round(float(q), 2), fold=fold, **folds[-1]))
        s = pd.DataFrame(folds).mean().to_dict()
        s['rmse'] = float(np.sqrt(s['mse']))
        summaries.append(dict(q=round(float(q), 2), **s))
    return summaries, details


def diagnostics():
    """检查叶节点支持量、叶内人数约束及正则化的实际收缩。"""
    from sklearn.linear_model import LinearRegression
    leaves, controls, regularization = [], [], []
    for depth in [3, 4, 5, None]:
        for fold, (tr, te) in enumerate(CV):
            p = pipeline(DecisionTreeRegressor(max_depth=depth, random_state=42), False)
            p.fit(X.iloc[tr], Y[tr])
            tree = p[-1].tree_
            sizes = tree.n_node_samples[tree.children_left == -1]
            leaves.append(dict(depth=str(depth), fold=fold, leaves=len(sizes),
                               mean_leaf=sizes.mean(), small_leaves=int((sizes <= 5).sum()),
                               single_leaves=int((sizes == 1).sum())))
    save('tree_leaf_diagnostics', leaves)
    for n in [1, 5, 10, 20]:
        s, folds, pred = evaluate(DecisionTreeRegressor(min_samples_leaf=n, random_state=42), 'reg', False)
        controls.append(dict(min_samples_leaf=n, **s))
        if n == 10:
            folds.to_csv(OUT/'TreeLeaf10_folds.csv', index=False)
            pred.to_csv(OUT/'TreeLeaf10_oof.csv', index=False)
    save('tree_leaf_control', controls)
    for fold, (tr, te) in enumerate(CV):
        for alpha in [0] + ALPHAS:
            model = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
            p = pipeline(model)
            p.fit(X.iloc[tr], Y[tr])
            z = p[:-1].transform(X.iloc[tr])
            eigen = np.linalg.eigvalsh(z.T @ z)
            regularization.append(dict(fold=fold, alpha=alpha,
                coefficient_norm=float(np.linalg.norm(p[-1].coef_)),
                condition=float(np.sqrt(eigen.max()/eigen.min())),
                effective_df=float(np.sum(eigen/(eigen+alpha))),
                lasso_zero_threshold=float(np.max(np.abs(z.T @ (Y[tr]-Y[tr].mean())))/len(tr))))
    save('regularization_diagnostics', regularization)


def plot_pruned_tree():
    fig = ROOT / 'figures'
    fig.mkdir(exist_ok=True)
    tr,te=CV[0];im=SimpleImputer(strategy='median');xx=im.fit_transform(X.iloc[tr])
    path=DecisionTreeRegressor(random_state=42).cost_complexity_pruning_path(xx,Y[tr])
    a=float(np.quantile(path.ccp_alphas,.9))
    tree=DecisionTreeRegressor(random_state=42,ccp_alpha=a).fit(xx,Y[tr])
    plt.figure(figsize=(12,6))
    plot_tree(tree,feature_names=X.columns,filled=True,rounded=True,fontsize=11,impurity=False,precision=2)
    plt.tight_layout();plt.savefig(fig/'pruned_tree.png',dpi=180,bbox_inches='tight');plt.close()
    save('tree_nodes',[dict(node=i,feature=X.columns[v] if v>=0 else 'leaf',threshold=tree.tree_.threshold[i],samples=tree.tree_.n_node_samples[i],value=tree.tree_.value[i,0,0]) for i,v in enumerate(tree.tree_.feature)])

def regularization_checks():
    rows=[]
    for a in [.01,.1,1,10,100,1000]:
        s,_,_=evaluate(Lasso(alpha=a,max_iter=10000),'reg')
        rows.append(dict(alpha=a,**s))
    save('lasso_check',rows)
    coeff=pd.read_csv(OUT/'coefficients.csv');summary=[]
    for (model,a),group in coeff.groupby(['model','alpha']):
        z=(group[list(X.columns)]==0).sum(axis=1)
        summary.append(dict(model=model,alpha=a,min_zero=int(z.min()),max_zero=int(z.max())))
    save('coefficient_zeros',summary)

def run():
    rows=[]
    for d in [1,2,3,4,5,6,8,10,None]:
        s,_,_=evaluate(DecisionTreeRegressor(max_depth=d,random_state=42),'reg',False)
        rows.append(dict(model='Tree',parameter='max_depth',value=str(d),**s))
    for a in ALPHAS:
        s,_,_=evaluate(Ridge(alpha=a),'reg'); rows.append(dict(model='Ridge',parameter='alpha',value=a,**s))
    pruning, details = pruning_scan([0,0.25,0.5,0.75,0.9,0.95,1])
    save('pruning_folds', details)
    for s in pruning:
        q = s.pop('q')
        rows.append(dict(model='PrunedTree',parameter='path_quantile',value=q,**s))
    save('regression_scan',rows)
    dense, _ = pruning_scan(np.linspace(.75, .99, 25))
    save('pruning_dense', dense)
    coeff=[]
    for cls in [Ridge,Lasso]:
        for a in ALPHAS:
            for fold,(tr,te) in enumerate(CV):
                p=pipeline(cls(alpha=a,max_iter=10000) if cls==Lasso else cls(alpha=a)); p.fit(X.iloc[tr],Y[tr])
                coeff.append(dict(model=cls.__name__,alpha=a,fold=fold,**dict(zip(X.columns,p[-1].coef_))))
    save('coefficients',coeff)
    diagnostics()
    X.corr().to_csv(OUT/'correlation.csv')
    regularization_checks()
    plot_pruned_tree()
    return rows
if __name__=='__main__': run()
