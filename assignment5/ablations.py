"""Explicit experiment plan; full-data seed zero runs are reused."""
from pathlib import Path


ROOT = Path(__file__).resolve().parent
from data import RUNS


def experiments():
    for model in ('mlp', 'cnn', 'vit'):
        for fraction in (.1, .25, .5):
            yield dict(name=f'data_{model}_{int(fraction*100)}', model_name=model,
                       seed=0, fraction=fraction)
    yield dict(name='wide_mlp', model_name='mlp', seed=0, hidden=512)
    yield dict(name='no_position_vit', model_name='vit', seed=0, no_position=True)
    for mask in ('border','center'):
        yield dict(name=f'mask_{mask}_cnn', model_name='cnn', seed=0, mask=mask)


def run_all():
    from train import run
    from artifacts import find_completed,next_attempt,expected_settings
    for entry in experiments():
        config = entry.copy()
        name = config.pop('name')
        experiment = RUNS/'02_ablations'/name
        if find_completed(experiment,expected_settings(**config)) is None:
            run(out=next_attempt(experiment), **config)


def ablation_run(entry):
    from artifacts import require_completed,expected_settings
    config=entry.copy()
    name=config.pop('name')
    return require_completed(RUNS/'02_ablations'/name,expected_settings(**config))


def evaluate_masks():
    """Paired image-level accuracy contrasts, without fitting on test outcomes."""
    import json
    import numpy as np
    from scipy.stats import binomtest
    from data import DEFAULT_DATA,load_arrays
    from infer import run as infer
    labels=load_arrays(DEFAULT_DATA)['test_y']
    majority=(labels==5).astype(int)
    reference=np.genfromtxt(ROOT/'preds/cnn_s0.csv',delimiter=',',skip_header=1)[:,8].astype(int)
    full_correct=(reference==labels).astype(int)
    results={}
    for name,baseline in [('mask_border_cnn',majority),('mask_center_cnn',full_correct)]:
        entry=next(e for e in experiments() if e['name']==name)
        destination=ROOT/'results/03_ablations'/name
        destination.mkdir(parents=True,exist_ok=True)
        infer(ablation_run(entry)/'best.pt',out=destination/'predictions.csv')
        predicted=np.genfromtxt(destination/'predictions.csv',delimiter=',',skip_header=1)[:,8].astype(int)
        correctness=(predicted==labels).astype(int)
        difference=correctness-baseline
        wins,losses=int((difference==1).sum()),int((difference==-1).sum())
        counts=np.random.default_rng(2026).multinomial(len(labels),[wins/len(labels),losses/len(labels),float((difference==0).mean())],size=10000)
        bootstrap=(counts[:,0]-counts[:,1])/len(labels)
        results[name]=dict(baseline='majority_nv' if name=='mask_border_cnn' else 'full_cnn_seed0',
                           model_acc=float(correctness.mean()),baseline_acc=float(baseline.mean()),
                           accuracy_difference=float(difference.mean()),wins=wins,losses=losses,
                           bootstrap_95pct=np.quantile(bootstrap,[.025,.975]).tolist(),
                           mcnemar_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
                           bootstrap_seed=2026,bootstrap_repeats=10000,unit='image; patients not grouped')
    (ROOT/'results/03_ablations/mask_contrasts.json').write_text(json.dumps(results,indent=2))
    return results


if __name__ == '__main__':
    run_all()
