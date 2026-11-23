"""一键运行课程实验、数据探索及报告汇总；依赖见 requirements.txt。"""
import contextlib
import importlib.util
import io
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from common import *
import classify
import regress
import ablations

CONT = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
UNITS = ['岁', 'mmHg', 'mg/dl', 'bpm', 'ST 段压低量（题面未给单位）']

def explore_data():
    df = DF
    out = ROOT / 'results' / 'exploration'
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / 'figures').mkdir(exist_ok=True)
    labels = df.num.value_counts().sort_index().rename_axis('num').reset_index(name='人数')
    labels['占比（%）'] = labels['人数'] / len(df) * 100
    stats = df[CONT].describe().T[['min', '25%', '50%', '75%', 'max']]
    stats.columns = ['最小值', 'Q1', '中位数', 'Q3', '最大值']
    stats.insert(0, '单位', UNITS)
    stats = stats.rename_axis('特征').reset_index()
    categories = pd.concat([
        df[c].value_counts(dropna=False).sort_index().rename_axis('取值').reset_index(name='人数').assign(特征=c)
        for c in df.columns if c not in CONT + ['num']
    ], ignore_index=True)[['特征', '取值', '人数']]
    missing = df.isna().sum().rename_axis('列').reset_index(name='缺失数')
    grouped = df.groupby('num')[CONT].agg(['count', 'median', 'mean'])
    corr = df[CONT + ['num']].corr(method='spearman')
    for name, frame in [('labels', labels), ('continuous', stats), ('categories', categories),
                        ('missing', missing)]:
        frame.to_csv(out / f'{name}.csv', index=False)
    grouped.to_csv(out / 'by_grade.csv')
    corr.to_csv(out / 'spearman.csv')

    fig, axes = plt.subplots(2, 3, figsize=(9, 4.8), layout='constrained')
    for ax, c in zip(axes.flat, CONT):
        ax.hist(df[c].dropna(), bins=15, color='#487aa1', edgecolor='white')
        ax.set(xlabel=c, ylabel='Count')
    axes.flat[-1].axis('off')
    fig.savefig(ROOT / 'figures' / 'eda_distributions.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 2.6), layout='constrained')
    ax.bar(labels.num, labels['人数'], color='#487aa1')
    ax.set(xlabel='num', ylabel='Count', xticks=range(5))
    for x, y in zip(labels.num, labels['人数']):
        ax.text(x, y, str(y), ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, 185)
    fig.savefig(ROOT / 'figures' / 'eda_labels.png', dpi=150)
    plt.close(fig)
    fig = ROOT / 'figures'
    plt.figure(figsize=(6,4));plt.boxplot([DF.loc[DF.num==v,'oldpeak'] for v in range(5)],tick_labels=range(5));plt.xlabel('num');plt.ylabel('oldpeak');plt.tight_layout();plt.savefig(fig/'oldpeak.png',dpi=180);plt.close()

def verify_baselines():
    spec=importlib.util.spec_from_file_location('reference',DATA/'baselines.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    old=os.getcwd();os.chdir(DATA)
    baseline={}
    try:
        with contextlib.redirect_stdout(io.StringIO()):ref.heart(baseline)
    finally:os.chdir(old)
    checks=[];mine={}
    for name,m,k,scale in [('SVM (linear)',SVC(kernel='linear'),'cls',True),('SVM (RBF)',SVC(),'cls',True),('Lasso (alpha=0.01)',Lasso(alpha=.01),'reg',True),('Ridge (alpha=1)',Ridge(alpha=1),'reg',True),('Regression Tree (d=3)',DecisionTreeRegressor(max_depth=3,random_state=42),'reg',False)]:
        s,folds,pred=evaluate(m,k,scale);key='cleveland/'+k+'/'+name;mine[key]={}
        for metric,v in baseline[key].items():
            mine[key][metric]=round(s[metric],6);checks.append(dict(model=name,metric=metric,baseline=v,mine=s[metric],difference=s[metric]-v))
    save('verification',checks);(OUT/'mine.json').write_text(json.dumps(mine,indent=2))
    assert max(abs(r['difference']) for r in checks)<.01
    dummy=[]
    for tr,te in CV:
        yy=Y[te];pr=np.full(len(te),Y[tr].mean());dummy.append(dict(r2=r2_score(yy,pr),mae=mean_absolute_error(yy,pr),mse=mean_squared_error(yy,pr),accuracy=float(np.mean(yy==0))))
    save('dummy',dummy)

def summarize_models():
    grade_rows, coeff_rows, pair_rows = [], [], []
    for name, model, kind, scale in [
        ('Linear SVM', SVC(kernel='linear', C=.01), 'cls', True),
        ('RBF SVM', SVC(C=1, gamma=.01), 'cls', True),
        ('Ridge', Ridge(alpha=10), 'reg', True),
        ('Tree3', DecisionTreeRegressor(max_depth=3, random_state=42), 'reg', False),
        ('Tree4', DecisionTreeRegressor(max_depth=4, random_state=42), 'reg', False),
        ('OLS', LinearRegression(), 'reg', True),
    ]:
        score, folds, pred = evaluate(model, kind, scale)
        folds.to_csv(OUT / f'{name.replace(" ", "_")}_folds.csv', index=False)
        pred.to_csv(OUT / f'{name.replace(" ", "_")}_oof.csv', index=False)
        pair_rows.append(dict(model=name, **score))
        if kind == 'reg':
            pred['error'] = pred.prediction - pred.truth
            for grade, group in pred.groupby('truth'):
                grade_rows.append(dict(model=name, grade=int(grade), n=len(group),
                                       bias=group.error.mean(), mae=group.error.abs().mean(),
                                       rmse=np.sqrt(np.mean(group.error**2)),
                                       prediction=group.prediction.mean()))
        if name not in ['OLS', 'Ridge', 'Linear SVM']:
            continue
        for fold, (tr, te) in enumerate(CV):
            p = pipeline(model, scale)
            p.fit(X.iloc[tr], (Y[tr] > 0).astype(int) if kind == 'cls' else Y[tr])
            values = p[-1].coef_.reshape(-1)
            coeff_rows.append(dict(model=name, fold=fold, **dict(zip(X, values))))
    save('selected_models', pair_rows)
    save('grade_errors', grade_rows)
    save('selected_coefficients', coeff_rows)


    errors=[]
    for name in ['Tree3','Tree4']:
        p=pd.read_csv(OUT/(name+'_oof.csv'));e=np.abs(p.truth-p.prediction);large=e>1
        errors.append(dict(model=name,count=int(large.sum()),squared_share=float((e[large]**2).sum()/(e**2).sum()),absolute_share=float(e[large].sum()/e.sum()),max_error=float(e.max()),worst_row=int(p.loc[e.idxmax(),'row'])))
    save('error_contribution',errors)

def classification_from_predictions():
    """复用主模型的折外预测，计算混淆矩阵与回归分类阈值对照。"""
    p = pd.read_csv(OUT / 'Linear_SVM_oof.csv')
    save('confusion', confusion_matrix(p.truth, p.prediction))
    p = pd.read_csv(OUT / 'Ridge_oof.csv')
    rows = []
    for threshold in [.3, .5, .7, 1.]:
        folds = []
        for _, part in p.groupby('fold'):
            truth = part.truth.to_numpy() > 0
            score = part.prediction.to_numpy()
            folds.append(dict(auc=roc_auc_score(truth, score),
                              accuracy=accuracy_score(truth, score > threshold),
                              f1=f1_score(truth, score > threshold)))
        rows.append(dict(model='Ridge', threshold=threshold, **pd.DataFrame(folds).mean().to_dict()))
    save('regression_classifier', rows)

def main():
    explore_data()
    classify.run()
    regress.run()
    ablations.run()
    verify_baselines()
    summarize_models()
    classification_from_predictions()
    print('实验完成，结果保存在 results/ 和 figures/。')

if __name__ == '__main__':
    main()
