"""Metrics shared by training and independent inference."""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)


def calibration_bins(probs, labels):
    confidence, pred = probs.max(1), probs.argmax(1)
    rows = []
    for low, high in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        selected = (confidence > low) & (confidence <= high)
        rows.append([int(selected.sum()), float(confidence[selected].mean()) if selected.any() else 0.,
                     float((pred[selected] == labels[selected]).mean()) if selected.any() else 0.])
    return np.asarray(rows)


def metrics(probs, labels):
    pred = probs.argmax(1)
    bins = calibration_bins(probs, labels)
    return dict(acc=float((pred == labels).mean()),
                bacc=float(balanced_accuracy_score(labels, pred)),
                macro_f1=float(f1_score(labels, pred, labels=range(7), average='macro', zero_division=0)),
                per_class_recall=recall_score(labels, pred, labels=range(7), average=None, zero_division=0).tolist(),
                auc_ovr=float(roc_auc_score(labels, probs, multi_class='ovr', average='macro')),
                auc_mel=float(roc_auc_score(labels == 4, probs[:, 4])),
                ece=float((bins[:, 0] * abs(bins[:, 1] - bins[:, 2])).sum() / len(labels)),
                confusion=confusion_matrix(labels, pred, labels=range(7)).tolist())


# Assignment 5 erratum, 2026-12-27. Apply both limits to each seed before rounding.
REFERENCE_TOLERANCE = {'macro_f1': 0.030, 'acc': 0.015}


def reference_deltas(result, reference):
    target = reference[result['model']]['seeds'][str(result['seed'])]
    return {key: result[key] - target[key] for key in ('macro_f1', 'acc')}


def within_tolerance(deltas):
    return all(abs(deltas[key]) <= limit for key, limit in REFERENCE_TOLERANCE.items())
