"""Validation-only temperature fit and selective prediction statistics."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from data import DEFAULT_DATA, load_arrays
from evaluation import metrics, calibration_bins
from infer import load_checkpoint, logits_for


def fit_temperature(logits, labels):
    values = np.asarray(logits, dtype=np.float64)
    def nll(log_temperature):
        scaled = values / np.exp(log_temperature)
        return float((logsumexp(scaled, axis=1)-scaled[np.arange(len(labels)),labels]).mean())
    result = minimize_scalar(nll, bounds=(-5.,5.), method='bounded',options={'xatol':1e-10})
    if not result.success:
        raise RuntimeError(f'Temperature fit failed: {result.message}')
    return float(np.exp(result.x)), nll(0.), float(result.fun)


def risk_coverage(probs, labels):
    # Stable sorting makes ties deterministic, including the majority baseline.
    order = np.argsort(-probs.max(1),kind='stable')
    risk = np.cumsum(probs.argmax(1)[order] != labels[order]) / np.arange(1,len(labels)+1)
    coverage = np.arange(1,len(labels)+1)/len(labels)
    allowed = coverage[risk < .1]
    return dict(coverage=coverage.tolist(),risk=risk.tolist(),
                coverage_below_10pct=float(allowed.max()) if len(allowed) else 0.,
                risk_at_80pct=float(risk[int(np.ceil(.8*len(labels)))-1]))


def validation_cutoff(validation, val_labels, testing, test_labels):
    """Freeze the largest validation prefix below 10% risk, keeping tied scores together."""
    confidence = validation.max(1)
    order = np.argsort(-confidence, kind='stable')
    errors = (validation.argmax(1) != val_labels)[order].cumsum()
    ends = np.r_[np.diff(confidence[order]) != 0, True]
    eligible = np.flatnonzero(ends & (10 * errors < np.arange(1, len(order)+1)))
    count = int(eligible[-1]+1) if eligible.size else 0
    threshold = float(confidence[order[count-1]]) if count else None
    keep = testing.max(1) >= threshold if count else np.zeros(len(testing), dtype=bool)
    wrong = testing.argmax(1) != test_labels
    return dict(threshold=threshold, val_accepted=count, val_total=len(order),
                val_errors=int(errors[count-1]) if count else 0,
                test_accepted=int(keep.sum()), test_total=len(testing),
                test_errors=int(wrong[keep].sum()), coverage=float(keep.mean()),
                risk=float(wrong[keep].mean()) if keep.any() else None)


def melanoma_stats(probs, labels, threshold=.5):
    positive = labels == 4
    detected = probs[:,4] >= threshold
    return dict(threshold=threshold,sensitivity=float(detected[positive].mean()),
                specificity=float((~detected[~positive]).mean()),
                false_negatives=int((positive & ~detected).sum()))


def selective_melanoma(probs,labels,coverage=.8):
    count=int(np.ceil(coverage*len(labels)))
    selected=np.argsort(-probs.max(1),kind='stable')[:count]
    accepted=np.zeros(len(labels),dtype=bool)
    accepted[selected]=True
    positive=labels==4
    pred=probs.argmax(1)
    return dict(accepted=count,referred=len(labels)-count,
                accepted_melanoma=int((positive & accepted).sum()),
                referred_melanoma=int((positive & ~accepted).sum()),
                accepted_melanoma_false_negatives=int((positive & accepted & (pred!=4)).sum()),
                accepted_melanoma_false_positives=int((~positive & accepted & (pred==4)).sum()))


def run(checkpoint, out):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, metadata = load_checkpoint(checkpoint,device)
    arrays = load_arrays(DEFAULT_DATA)
    validation = logits_for(model,metadata,arrays,'val',device).numpy()
    testing = logits_for(model,metadata,arrays,'test',device).numpy()
    temperature,before_nll,after_nll=fit_temperature(validation,arrays['val_y'])
    probs=torch.from_numpy(testing).softmax(1).numpy()
    calibrated=torch.from_numpy(testing/temperature).softmax(1).numpy()
    labels=arrays['test_y']
    result=dict(temperature=temperature,fit_split='val',val_nll_before=before_nll,val_nll_after=after_nll,
                raw=metrics(probs,labels),scaled=metrics(calibrated,labels),
                raw_bins=calibration_bins(probs,labels).tolist(),
                scaled_bins=calibration_bins(calibrated,labels).tolist(),
                raw_selective=risk_coverage(probs,labels),scaled_selective=risk_coverage(calibrated,labels),
                melanoma_raw=melanoma_stats(probs,labels),melanoma_scaled=melanoma_stats(calibrated,labels),
                mean_confidence=float(probs.max(1).mean()),accuracy=float((probs.argmax(1)==labels).mean()))
    one_hot=np.eye(7)[labels]
    result['brier_raw']=float(np.mean(np.sum((probs-one_hot)**2,axis=1)))
    result['brier_scaled']=float(np.mean(np.sum((calibrated-one_hot)**2,axis=1)))
    result['validation_cutoff'] = validation_cutoff(torch.from_numpy(validation).softmax(1).numpy(),
                                                     arrays['val_y'], probs, labels)
    result['melanoma_selective80']=selective_melanoma(probs,labels)
    destination=Path(out)
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Only the raw risk curve is plotted. Rebuild it from predictions when evaluating.
    summary = result.copy()
    for key in ('raw_selective', 'scaled_selective'):
        summary[key] = {k: v for k, v in result[key].items() if k not in ('coverage', 'risk')}
    destination.write_text(json.dumps(summary, indent=2))
    return result
