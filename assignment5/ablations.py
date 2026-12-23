"""Explicit experiment plan; full-data seed zero runs are reused."""
import json

import numpy as np

from artifacts import expected_settings, main_run, require_completed, run_missing
from data import DEFAULT_DATA, ROOT, RUNS, load_arrays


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
    run_missing(RUNS/'02_ablations', experiments())


def ablation_run(entry):
    config=entry.copy()
    name=config.pop('name')
    return require_completed(RUNS/'02_ablations'/name,expected_settings(**config))


def evaluate_masks(predictions, labels):
    """Paired accuracy contrasts on the same verified predictions as the F1 analysis."""
    from scipy.stats import binomtest
    majority = (labels == 5).astype(int)
    full_correct = (predictions['cnn_s0'] == labels).astype(int)
    results = {}
    for name, baseline in [('mask_border_cnn', majority), ('mask_center_cnn', full_correct)]:
        correctness = (predictions[name] == labels).astype(int)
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


def compare_f1(records, ablations):
    """Resample test images within true class, shared across models, seeds and fractions."""
    labels = load_arrays(DEFAULT_DATA)['test_y']
    entries = {e['name']: e for e in experiments()}
    predictions = {}

    def add(key, directory, record):
        with np.load(directory/'test_predictions.npz') as saved:
            np.testing.assert_array_equal(saved['labels'], labels)
            pred = saved['logits'].argmax(1)
        matrix = np.bincount(labels*7+pred, minlength=49).reshape(7,7)
        np.testing.assert_array_equal(matrix, record['confusion'])
        predictions[key] = pred

    for model, runs in records.items():
        for seed, row in enumerate(runs):
            add(f'{model}_s{seed}', main_run(model, seed), row)
    for key, entry in entries.items():
        add(key, ablation_run(entry), ablations[key])
    evaluate_masks(predictions, labels)
    for key in ('mask_border_cnn', 'mask_center_cnn'):
        del predictions[key]

    repeats = 5000
    scores = bootstrap_f1(labels, predictions, repeats)
    means = {m: np.mean([scores[f'{m}_s{s}'] for s in range(3)], axis=0) for m in records}
    results = dict(repeats=repeats, seed=2026, unit='image, stratified by true class, fixed checkpoints',
                   mean_over_seeds={}, seed0_by_fraction={})
    for a,b in [('cnn','mlp'),('vit','mlp'),('vit','cnn')]:
        key = f'{a}-{b}'
        results['mean_over_seeds'][key] = contrast(means[a],means[b])
        results['seed0_by_fraction'][key] = {
            str(f): contrast(scores[f'data_{a}_{f}'],scores[f'data_{b}_{f}']) for f in (10,25,50)}
        results['seed0_by_fraction'][key]['100'] = contrast(scores[f'{a}_s0'],scores[f'{b}_s0'])
    results['no_position-full'] = contrast(scores['no_position_vit'],scores['vit_s0'])
    results['wide-narrow'] = contrast(scores['wide_mlp'],scores['mlp_s0'])
    (ROOT/'results/03_ablations/f1_contrasts.json').write_text(json.dumps(results,indent=2))
    return results


def bootstrap_f1(labels, predictions, repeats):
    # Each class retains its original support. Only predicted counts and TP vary.
    support = np.bincount(labels)
    strata = [np.flatnonzero(labels == c) for c in range(7)]
    rng = np.random.default_rng(2026)
    scores = {key: np.empty(repeats+1) for key in predictions}
    for start in range(0,repeats+1,100):
        n = min(100, repeats+1-start)
        idx = np.concatenate([rng.choice(group, (n,len(group))) for group in strata], axis=1)
        if start == 0:
            idx[0] = np.arange(len(labels))
        offset = 7*np.arange(n)[:,None]
        for key, pred in predictions.items():
            sampled = pred[idx]
            bins = offset + sampled
            totals = np.bincount(bins.ravel(), minlength=n*7).reshape(n,7)
            tp = np.bincount(bins[sampled == labels[idx]], minlength=n*7).reshape(n,7)
            scores[key][start:start+n] = (2*tp/(support+totals)).mean(1)

    return scores


def contrast(left, right):
    delta = left - right
    return dict(delta=float(delta[0]), ci95=np.quantile(delta[1:], [.025,.975]).tolist())


if __name__ == '__main__':
    run_all()
