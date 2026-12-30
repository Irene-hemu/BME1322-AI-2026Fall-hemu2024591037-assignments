"""Explicit experiment plan; full-data seed zero runs are reused."""
import torch
from torch.nn import functional as F
from explain import rollout_batch
from infer import load_checkpoint

import numpy as np

from helpers.artifacts import expected_settings, main_run, require_completed, run_missing
from data import DEFAULT_DATA, Derma, RUNS, load_arrays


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
    masks = evaluate_masks(predictions, labels)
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
    return results, masks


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


@torch.no_grad()
def check_position(full_checkpoint, no_position_checkpoint):
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full,full_meta=load_checkpoint(full_checkpoint,device)
    no_position,metadata=load_checkpoint(no_position_checkpoint,device)
    if metadata['model']!='vit' or not metadata['no_position']:
        raise ValueError('Expected a ViT trained with frozen zero position embeddings')
    if full_meta['model']!='vit' or full_meta.get('no_position',False):
        raise ValueError('Expected a standard ViT as the position-embedding control')
    assert torch.count_nonzero(no_position.pos_embed)==0
    arrays=load_arrays(DEFAULT_DATA)
    dataset=Derma(arrays['val_x'],arrays['val_y'])
    dataset.tf.transforms[-1].mean=metadata['mean']
    dataset.tf.transforms[-1].std=metadata['std']
    x=torch.stack([dataset[i][0] for i in range(32)]).to(device)
    permutation=torch.randperm(49,generator=torch.Generator().manual_seed(2026)).to(device)
    patches=F.unfold(x,kernel_size=4,stride=4)
    shuffled=F.fold(patches[:,:,permutation],output_size=(28,28),kernel_size=4,stride=4)
    base_logits=no_position(x)
    shuffled_logits=no_position(shuffled)
    logit_error=float((base_logits-shuffled_logits).abs().max())
    original_map=rollout_batch(no_position,x).flatten(1)
    permuted_map=rollout_batch(no_position,shuffled).flatten(1)
    restored=permuted_map[:,torch.argsort(permutation).cpu()]
    rollout_error=float((original_map-restored).abs().max())
    if logit_error>1e-5 or rollout_error>1e-6:
        raise AssertionError(f'Permutation equivariance failed: logits={logit_error}, rollout={rollout_error}')
    full_original,full_shuffled=full(x),full(shuffled)
    # Compare spatial organization to random placement of the same 49 values.
    # Expected squared difference of two distinct draws = 2 * sample variance.
    def roughness(maps):
        grid = maps.reshape(-1,7,7).double()
        variance = grid.flatten(1).var(1)
        if torch.any(variance <= 0):
            raise ValueError('Constant rollout has undefined relative roughness')
        horizontal = grid.diff(dim=2).square().mean((1,2))
        vertical = grid.diff(dim=1).square().mean((1,2))
        ratio = (horizontal + vertical) / (4 * variance)
        return dict(median=float(ratio.quantile(.5)),
                    below_random=int((ratio < 1).sum()), values=ratio.tolist())

    result=dict(rollout_count=len(restored), no_position_roughness=roughness(original_map),
                full_position_roughness=roughness(rollout_batch(full,x)),
                split='val',indices=list(range(32)),patch_permutation=permutation.cpu().tolist(),
                no_position_logit_max_abs_diff=logit_error,
                no_position_rollout_unpermuted_max_abs_diff=rollout_error,
                no_position_argmax_unchanged=bool(torch.equal(base_logits.argmax(1),shuffled_logits.argmax(1))),
                full_position_logit_max_abs_diff=float((full_original-full_shuffled).abs().max()),
                full_position_probability_max_abs_diff=float((full_original.softmax(1)-full_shuffled.softmax(1)).abs().max()),
                full_position_argmax_changed_count=int((full_original.argmax(1)!=full_shuffled.argmax(1)).sum()))
    return result
