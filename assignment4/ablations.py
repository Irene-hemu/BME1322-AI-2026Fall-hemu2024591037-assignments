"""四项必做消融，以及报告使用的编码和等级权重对照。"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from common import *
def information_groups():
    routine = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg']
    stress = routine + ['thalach', 'exang', 'oldpeak', 'slope']
    groups = []
    feature_rows, tree_folds = [], []
    for setting, columns in [('routine', routine), ('routine_stress', stress), ('all', list(X))]:
        for name, model, kind, scale in [
            ('Linear SVM', SVC(kernel='linear'), 'cls', True),
            ('RBF SVM', SVC(), 'cls', True),
            ('Ridge', Ridge(alpha=1), 'reg', True),
            ('Tree', DecisionTreeRegressor(max_depth=3, random_state=42), 'reg', False),
        ]:
            score, folds, _ = evaluate(model, kind, scale, x=X[columns])
            groups.append(dict(setting=setting, model=name, **score))
            if setting != 'routine':
                model_name = {'Linear SVM': 'linear', 'RBF SVM': 'rbf'}.get(name, name)
                feature_rows.append(dict(experiment='features', model=model_name,
                    setting='all' if setting == 'all' else 'without_ca_thal', **score))
                if name == 'Tree':
                    tree_folds.extend(dict(remove=setting != 'all', **row)
                                      for row in folds.to_dict('records'))
    save('information_groups', groups)
    save('ablation_tree_folds', tree_folds)
    return feature_rows


def encoding_check():
    # Hold hyperparameters fixed: this checks encoding, not a new tuning contest.
    nominal = ['cp', 'restecg', 'thal']
    remaining = [c for c in X if c not in nominal]
    encoded_rows = []
    for name, model, kind in [('Linear SVM', SVC(kernel='linear', C=.01), 'cls'),
                               ('Ridge', Ridge(alpha=10), 'reg')]:
        for encoded in [False, True]:
            fold_rows = []
            for tr, te in CV:
                steps = [('impute', SimpleImputer(strategy='median'))]
                if encoded:
                    transform = ColumnTransformer([
                        ('nominal', OneHotEncoder(categories=[[1, 2, 3, 4], [0, 1, 2], [3, 6, 7]],
                                                  handle_unknown='ignore', sparse_output=False),
                         [list(X).index(c) for c in nominal]),
                        ('numeric', 'passthrough', [list(X).index(c) for c in remaining])])
                    steps.append(('encode', transform))
                steps += [('scale', StandardScaler()), ('model', model)]
                p = Pipeline(steps)
                y = (Y > 0).astype(int) if kind == 'cls' else Y
                p.fit(X.iloc[tr], y[tr])
                prediction = p.predict(X.iloc[te])
                fold_rows.append(dict(auc=roc_auc_score(y[te], p.decision_function(X.iloc[te]))) if kind == 'cls'
                                 else dict(r2=r2_score(y[te], prediction), mae=mean_absolute_error(y[te], prediction)))
            encoded_rows.append(dict(model=name, encoding='onehot' if encoded else 'original',
                                     **pd.DataFrame(fold_rows).mean().to_dict()))
    save('encoding_check', encoded_rows)

def grade_weighting():
    scores, grades = [], []
    for weighted in [False, True]:
        fold_rows, predictions = [], []
        for fold, (tr, te) in enumerate(CV):
            p = pipeline(Ridge(alpha=10))
            # Equal total loss weight per grade, using training labels only.
            counts = np.bincount(Y[tr].astype(int), minlength=5)
            weights = len(tr) / (5 * counts[Y[tr].astype(int)])
            p.fit(X.iloc[tr], Y[tr], **({'model__sample_weight': weights} if weighted else {}))
            pred = p.predict(X.iloc[te])
            fold_rows.append(dict(r2=r2_score(Y[te], pred), mae=mean_absolute_error(Y[te], pred),
                                  mse=mean_squared_error(Y[te], pred)))
            predictions.extend(dict(row=int(i), truth=int(Y[i]), prediction=float(v)) for i, v in zip(te, pred))
        s = pd.DataFrame(fold_rows).mean().to_dict()
        scores.append(dict(weighted=weighted, rmse=float(np.sqrt(s['mse'])), **s))
        pred = pd.DataFrame(predictions)
        pred['error'] = pred.prediction - pred.truth
        for grade, group in pred.groupby('truth'):
            grades.append(dict(weighted=weighted, grade=grade, bias=group.error.mean(),
                               mae=group.error.abs().mean(), prediction=group.prediction.mean()))
    save('grade_weighting', scores)
    save('grade_weighting_errors', grades)

def run():
    rows = information_groups()
    for kernel in ['linear','rbf']:
        for scale in [True,False]:
            for c in [0.01,0.1,1,10,100]:
                s,_,_=evaluate(SVC(kernel=kernel,C=c),scale=scale)
                rows.append(dict(experiment='scaling',model=kernel,setting=str(scale),C=c,**s))
    for seed in range(10):
        tr,te=train_test_split(np.arange(len(Y)),test_size=.2,random_state=seed)
        s,_,_=evaluate(DecisionTreeRegressor(max_depth=3,random_state=42),'reg',False,cv=[(tr,te)])
        rows.append(dict(experiment='split',model='Tree',setting=seed,**s))
    for degree in [1,2]:
        for a in [1,10,100,1000,10000]:
            s,_,_=evaluate(Ridge(alpha=a),'reg',degree=2 if degree==2 else None)
            rows.append(dict(experiment='capacity',model='Ridge',setting=degree,alpha=a,**s))
    save('ablations',rows)
    encoding_check()
    grade_weighting()
    return rows
if __name__=='__main__': run()
