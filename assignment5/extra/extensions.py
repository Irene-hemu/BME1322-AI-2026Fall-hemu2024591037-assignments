"""Supplementary experiments, kept separate from the published reproduction protocol."""
import hashlib

import numpy as np
import torch

from helpers.artifacts import expected_settings, run_record, main_experiments, main_run, require_completed, run_missing
from infer import load_checkpoint, logits_for
from data import DEFAULT_DATA, RUNS, Derma, load_arrays

WEIGHTED = dict(model_name='cnn', seed=0, weighting='inverse_frequency')
NAME = 'weighted_cnn_s0'
# Reuse the existing numbered experiment folder when present.
BASE = next((p.parent for p in sorted(RUNS.glob(f'*_extensions/{NAME}')) if p.is_dir()),
            RUNS/'extensions')


def train_weighted():
    run_missing(BASE, [dict(name=NAME, **WEIGHTED)])


def region_masks(grid, generator):
    """Cover nine cells of a 7x7 map, sharing the random controls across models."""
    n = len(grid)
    order = torch.rand(n, 6, 49, generator=generator).argsort(-1)
    # Break tied attribution values independently of the five random controls.
    shuffled = order[:, 0]
    scores = grid.flatten(1).gather(1, shuffled)
    rank = scores.argsort(dim=1, descending=True, stable=True)
    top = shuffled.gather(1, rank[:, :9])
    center = torch.arange(49).view(7, 7)[2:5, 2:5].reshape(1, 9).expand(n, -1)
    indices = torch.cat([top[:, None], center[:, None], order[:, 1:, :9]], dim=1)
    masks = torch.zeros(n, 7, 49, dtype=torch.bool).scatter_(2, indices, True)
    grid_masks = masks.reshape(n, 7, 1, 7, 7)
    # Flips preserve the shape, perimeter and distances from the image center.
    top_mask = grid_masks[:, :1]
    flips = [top_mask.flip(dims) for dims in [(-1,), (-2,), (-2, -1)]]
    return torch.cat([grid_masks, *flips], dim=1).repeat_interleave(4, 3).repeat_interleave(4, 4)


def paired_mean_difference(delta):
    """Percentile interval for paired image differences, with models held fixed."""
    rng = np.random.default_rng(2026)
    draws = rng.choice(delta, (5000, len(delta))).mean(1)
    return dict(mean=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


@torch.no_grad()
def deletion_scores(model, images, targets, confidence, masks, replacement):
    # Follow the original prediction even if occlusion changes the winning class.
    changed = torch.where(masks, replacement[:, None], images[:, None])
    logits = torch.cat([model(x) for x in changed.flatten(0, 1).split(128)])
    probs = logits.softmax(1).reshape(len(images), masks.size(1), 7)
    kept = probs.gather(2, targets[:, None, None].expand(-1, masks.size(1), 1)).squeeze(-1)
    drops = confidence[:, None] - kept
    controls = [drops[:, 0], drops[:, 1], drops[:, 2:7].mean(1), drops[:, 7:].mean(1)]
    return torch.stack(controls, dim=1).double().numpy()


def occlusion_test(arrays):
    from explain import grad_cam, rollout_batch
    from torch.utils.data import DataLoader
    from torchvision.transforms.functional import gaussian_blur

    data = Derma(arrays['val_x'], arrays['val_y'])
    report = dict(split='val', count=len(data), seed=2026, bootstrap_draws=5000,
                  masked_cells=9, random_masks_per_image=5, flipped_masks_per_image=3, blur_kernel=9, blur_sigma=2.,
                  target='probability of original predicted class', models={})
    for name in ('cnn', 'vit'):
        checkpoint = main_run(name, 0)/'best.pt'
        model, meta = load_checkpoint(checkpoint, 'cpu')
        generator = torch.Generator().manual_seed(report['seed'])
        black = (-torch.tensor(meta['mean'])/torch.tensor(meta['std'])).view(1, 3, 1, 1)
        results = {'black': [], 'blur': []}
        constant = 0
        for x, _ in DataLoader(data, batch_size=64):
            with torch.no_grad():
                confidence, targets = model(x).softmax(1).max(1)
            if name == 'cnn':
                grid = torch.stack([grad_cam(model, image[None], int(target))[0]
                                    for image, target in zip(x, targets)])
            else:
                grid = rollout_batch(model, x)
            if not torch.isfinite(grid).all():
                raise ValueError('Non-finite heatmap')
            constant += int((grid.amax((1,2)) == grid.amin((1,2))).sum())
            masks = region_masks(grid, generator)
            blurred = gaussian_blur(x, report['blur_kernel'], report['blur_sigma'])
            for key, fill in [('black', black), ('blur', blurred)]:
                results[key].append(deletion_scores(model, x, targets, confidence, masks, fill))
        row = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   constant_maps=constant)
        for key, batches in results.items():
            top, center, random, flipped = np.concatenate(batches).T
            row[key] = dict(top=float(top.mean()), center=float(center.mean()), random=float(random.mean()),
                            flipped=float(flipped.mean()), top_minus_flipped=paired_mean_difference(top-flipped),
                            top_minus_random=paired_mean_difference(top-random),
                            top_minus_center=paired_mean_difference(top-center))
        report['models'][name] = row
    return report


def sensitivity_threshold(validation, labels, target=.90):
    """Highest inclusive mel threshold meeting a validation sensitivity target."""
    positives = validation[labels == 4, 4]
    if not 0 < target <= 1 or not len(positives) or not np.isfinite(positives).all():
        raise ValueError('Expected finite positive-class scores and a target in (0, 1]')
    required = int(np.ceil(len(positives)*target))
    return float(np.sort(positives)[-required])


def operating_point(probs, labels, threshold):
    from helpers.calibration import melanoma_stats
    row = melanoma_stats(probs, labels, threshold)
    flagged = probs[:, 4] >= threshold
    row['false_positives'] = int((flagged & (labels != 4)).sum())
    row['flagged'] = int(flagged.sum())
    return row


def evaluate_models(arrays):
    from ablations import bootstrap_f1, contrast
    from helpers.evaluation import metrics
    from helpers.verify import check

    weighted = require_completed(BASE/NAME, expected_settings(**WEIGHTED))
    record = run_record(weighted)
    record['verification'] = check(weighted/'best.pt', weighted)
    directories = {e['name']: main_run(e['model_name'], e['seed']) for e in main_experiments()}
    directories[NAME] = weighted
    val_y, test_y = arrays['val_y'], arrays['test_y']
    results = dict(fit_split='val', target=.90, validation_positives=int((val_y == 4).sum()),
                   test_size=len(test_y), test_positives=int((test_y == 4).sum()), runs={})
    predictions = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results['inference_device'] = str(device)
    for name, path in directories.items():
        checkpoint = path/'best.pt'
        model, meta = load_checkpoint(checkpoint, device)
        val = logits_for(model, meta, arrays, 'val', device).softmax(1).numpy()
        threshold = sensitivity_threshold(val, val_y, results['target'])
        validation = operating_point(val, val_y, threshold)
        if validation['sensitivity'] < results['target']:
            raise AssertionError('Validation cutoff fails its target')
        with np.load(path/'test_predictions.npz') as saved:
            np.testing.assert_array_equal(saved['labels'], test_y)
            test = torch.from_numpy(saved['logits']).softmax(1).numpy()
        results['runs'][name] = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                     validation=validation, test=operating_point(test, test_y, threshold),
                                     fixed=operating_point(test, test_y, .5))
        if name in ('cnn_s0', NAME):
            predictions[name] = test.argmax(1)
            np.testing.assert_allclose(metrics(val, val_y)['macro_f1'], meta['best_val_macro_f1'], atol=1e-12)
    scores = bootstrap_f1(test_y, predictions, 5000)
    results['weighted_minus_cnn_s0'] = dict(**contrast(scores[NAME], scores['cnn_s0']),
                                            repeats=5000, seed=2026, stratified_by='true label')
    return results, record


def evaluate():
    torch.set_num_threads(8)
    arrays = load_arrays(DEFAULT_DATA)
    screen, weighted = evaluate_models(arrays)
    from helpers.plotting import occlusion_effects
    occlusion = occlusion_test(arrays)
    occlusion_effects(occlusion)
    return dict(screening=screen, occlusion=occlusion, weighted_cnn_s0=weighted)
