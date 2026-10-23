"""V0.4-06: DAG edge ablation and direction study.

For the frozen 12-node feature set and the frozen 5-state MDL pipeline, this
script measures:

* the single-edge contribution when each edge is added to D0 (no feature edges);
* the leave-one-edge-out effect when each D6-waist edge is removed;
* clean direction reversals and two structure-preserving swaps;
* the effect of each edge on the true-class log score;
* concrete OOF samples whose prediction changes when an edge is removed.

Only training-fold labels are used for discretisation and CPT fitting.  The
official test set is not read.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import v0_4_core as core  # noqa: E402

if str(core.ROOT / "src") not in sys.path:
    sys.path.insert(0, str(core.ROOT / "src"))
from bayes_net_features_v0_4 import FEATURE_NAMES, extract_v04_continuous  # noqa: E402

OUT = core.V04 / "06_dag_edge_ablation"
NAMES = list(FEATURE_NAMES)
INDEX = {name: j for j, name in enumerate(NAMES)}
SHORT = ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "WR"]

# D6-waist in feature-index form.
E1 = (5, 6)    # H -> A
E2 = (3, 4)    # Ht -> Hb
E3 = (0, 3)    # Tu -> Ht
E4 = (7, 11)   # UL -> WR
E5 = (1, 9)    # Tl -> LL
E6 = (2, 5)    # V -> H
D6 = [E1, E2, E3, E4, E5, E6]
EDGE_LABELS = {
    E1: "H -> A", E2: "Ht -> Hb", E3: "Tu -> Ht",
    E4: "UL -> WR", E5: "Tl -> LL", E6: "V -> H",
}
PAIRS = ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2))


def csvw(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(edges, states_by_fold, y, folds):
    parents = core.edge_dict(edges)
    pred = np.zeros(len(y), dtype=int)
    proba = np.zeros((len(y), 10))
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        tr, va = states_by_fold[fold]
        n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
        p, pp, _ = core.fit_predict_bn(tr, y[train], va, parents, n_states, alpha=1.0)
        pred[valid], proba[valid] = p, pp
    result, cm = core.metrics(y, pred, proba)
    return pred, proba, result, cm


def cpt_arrays(states, labels, parent_index, child_index, alpha=1.0):
    parent_k = int(states[:, parent_index].max() + 1)
    child_k = int(states[:, child_index].max() + 1)
    flat = (labels * parent_k + states[:, parent_index]) * child_k + states[:, child_index]
    counts = np.bincount(flat, minlength=10 * parent_k * child_k).reshape(10, parent_k, child_k).astype(float)
    probs = (counts + alpha) / (counts.sum(axis=2, keepdims=True) + child_k * alpha)
    marginal_counts = counts.sum(axis=1)
    marginal = (marginal_counts + alpha) / (marginal_counts.sum(axis=1, keepdims=True) + child_k * alpha)
    return np.log(probs), np.log(marginal)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, base_names, images, y, _ = core.load_base()
    values = extract_v04_continuous(images)
    folds = core.folds(y)
    states_by_fold = {}
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        tr, cuts, _ = core.fit_mdl(values[train], y[train], categorical={5}, max_states=5)
        va = core.apply_mdl(values[valid], cuts, categorical={5})
        states_by_fold[fold] = (tr, va)
        print("prepared fold", fold, flush=True)

    catalog = {"D0_NB": [], "D6_waist": D6}
    for edge in D6:
        name = EDGE_LABELS[edge]
        catalog[f"single_{name}"] = [edge]
        catalog[f"without_{name}"] = [e for e in D6 if e != edge]
    # Clean reversals (no child gains a second feature parent).
    catalog["reverse_Tu_to_Ht"] = [E1, E2, (3, 0), E4, E5, E6]
    catalog["reverse_UL_to_WR"] = [E1, E2, E3, (11, 7), E5, E6]
    catalog["reverse_Tl_to_LL"] = [E1, E2, E3, E4, (9, 1), E6]
    catalog["reverse_V_to_H"] = [E1, E2, E3, E4, E5, (5, 2)]
    catalog["reverse_all_clean"] = [E1, E2, (3, 0), (11, 7), (9, 1), (5, 2)]
    # Structure-preserving swaps for the two edges whose direct reversal would
    # give the child two feature parents.
    catalog["swap_A_to_H"] = [E2, E3, E4, E5, (6, 5)]       # H loses V; A -> H
    catalog["swap_Hb_to_Ht"] = [E1, (4, 3), E4, E5, E6]     # Ht loses Tu; Hb -> Ht
    for name, edges in catalog.items():
        if not core.validate_edges(edges, len(NAMES)):
            raise ValueError(name)

    rows, fold_rows, preds, probas, cms = [], [], {}, {}, {}
    for name, edges in catalog.items():
        pred, proba, result, cm = evaluate(edges, states_by_fold, y, folds)
        preds[name], probas[name], cms[name] = pred, proba, cm
        rows.append({"dag": name, "edges": "|".join(EDGE_LABELS.get(e, f"{SHORT[e[0]]}->{SHORT[e[1]]}") for e in edges),
                     "edge_count": len(edges), **result})
        print(name, result, flush=True)
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            tr, va = states_by_fold[fold]
            p, pp, _ = core.fit_predict_bn(tr, y[train], va, core.edge_dict(edges),
                                           [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])])
            r, _ = core.metrics(y[valid], p, pp)
            fold_rows.append({"dag": name, "fold": fold, **r})
    csvw(OUT / "dag_ablation_metrics.csv", rows)
    csvw(OUT / "dag_ablation_fold_metrics.csv", fold_rows)

    baseline = next(row for row in rows if row["dag"] == "D6_waist")
    d0 = next(row for row in rows if row["dag"] == "D0_NB")
    edge_rows = []
    for edge in D6:
        label = EDGE_LABELS[edge]
        single = next(row for row in rows if row["dag"] == f"single_{label}")
        without = next(row for row in rows if row["dag"] == f"without_{label}")
        edge_rows.append({
            "edge": label,
            "single_minus_D0_accuracy": single["accuracy"] - d0["accuracy"],
            "single_minus_D0_macro_f1": single["macro_f1"] - d0["macro_f1"],
            "single_minus_D0_log_loss": single["log_loss"] - d0["log_loss"],
            "remove_from_D6_accuracy": without["accuracy"] - baseline["accuracy"],
            "remove_from_D6_macro_f1": without["macro_f1"] - baseline["macro_f1"],
            "remove_from_D6_log_loss": without["log_loss"] - baseline["log_loss"],
        })
    csvw(OUT / "edge_contributions.csv", edge_rows)

    # Direction comparisons.
    direction_rows = []
    for label, name in (
        ("Tu -> Ht", "D6_waist"), ("Ht -> Tu", "reverse_Tu_to_Ht"),
        ("UL -> WR", "D6_waist"), ("WR -> UL", "reverse_UL_to_WR"),
        ("Tl -> LL", "D6_waist"), ("LL -> Tl", "reverse_Tl_to_LL"),
        ("V -> H", "D6_waist"), ("H -> V", "reverse_V_to_H"),
        ("D6 all clean", "D6_waist"), ("all clean reversed", "reverse_all_clean"),
        ("H -> A", "D6_waist"), ("A -> H (swap)", "swap_A_to_H"),
        ("Ht -> Hb", "D6_waist"), ("Hb -> Ht (swap)", "swap_Hb_to_Ht"),
    ):
        row = next(r for r in rows if r["dag"] == name)
        direction_rows.append({"direction": label, "dag": name, **{k: row[k] for k in ("accuracy", "macro_f1", "log_loss")}})
    csvw(OUT / "direction_comparison.csv", direction_rows)

    # Per-edge effect on the true-class log score, and prediction flips.
    score_rows, example_rows, example_235_rows, flip_rows = [], [], [], []
    pooled_states = np.zeros((len(y), len(NAMES)), dtype=int)
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        tr, va = states_by_fold[fold]
        pooled_states[valid] = va
    for edge in D6:
        label = EDGE_LABELS[edge]
        base_pred = preds["D6_waist"]
        without_pred = preds[f"without_{label}"]
        base_proba = probas["D6_waist"]
        without_proba = probas[f"without_{label}"]
        flip_mask = base_pred != without_pred
        helpful_235 = flip_mask & np.isin(y, (2, 3, 5)) & (base_pred == y)
        flip_rows.append({"edge": label, "group": "all", "count": int(flip_mask.sum())})
        flip_rows.append({"edge": label, "group": "all_correct_to_wrong",
                          "count": int((flip_mask & (base_pred == y)).sum())})
        flip_rows.append({"edge": label, "group": "235_correct_to_wrong", "count": int(helpful_235.sum())})
        for index in np.flatnonzero(helpful_235)[:8]:
            example_235_rows.append({
                "edge": label,
                "sample_index": int(index),
                "true_label": int(y[index]),
                "D6_prediction": int(base_pred[index]),
                "without_edge_prediction": int(without_pred[index]),
                "D6_true_probability": float(base_proba[index, y[index]]),
                "without_edge_true_probability": float(without_proba[index, y[index]]),
                "D6_winning_probability": float(base_proba[index, base_pred[index]]),
                "without_edge_winning_probability": float(without_proba[index, without_pred[index]]),
                "states": "|".join(f"{SHORT[j]}={pooled_states[index, j]}" for j in range(len(SHORT))),
            })
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        tr, va = states_by_fold[fold]
        for edge in D6:
            parent_index, child_index = edge
            log_with, log_without = cpt_arrays(tr, y[train], parent_index, child_index)
            deltas = log_with[y[valid], va[:, parent_index], va[:, child_index]] - log_without[y[valid], va[:, child_index]]
            label = EDGE_LABELS[edge]
            score_rows.append({
                "fold": fold, "edge": label,
                "mean_delta_true_class_log_score": float(np.mean(deltas)),
                "mean_abs_delta": float(np.mean(np.abs(deltas))),
                "fraction_positive": float(np.mean(deltas > 0)),
                "fraction_negative": float(np.mean(deltas < 0)),
            })
            # Prediction flips when this edge is removed.
            base_pred = preds["D6_waist"][valid]
            without_pred = preds[f"without_{label}"][valid]
            flips = np.flatnonzero(base_pred != without_pred)
            order = flips[np.argsort(-np.abs(deltas[flips]))] if len(flips) else flips
            for local_index in order[:3]:
                global_index = valid[local_index]
                example_rows.append({
                    "edge": label,
                    "fold": fold,
                    "sample_index": int(global_index),
                    "true_label": int(y[global_index]),
                    "D6_prediction": int(base_pred[local_index]),
                    "without_edge_prediction": int(without_pred[local_index]),
                    "D6_correct": bool(base_pred[local_index] == y[global_index]),
                    "delta_true_class_log_score": float(deltas[local_index]),
                    "states": "|".join(f"{SHORT[j]}={va[local_index, j]}" for j in range(len(SHORT))),
                })
    csvw(OUT / "edge_score_effects.csv", score_rows)
    csvw(OUT / "edge_prediction_flip_examples.csv", example_rows)
    csvw(OUT / "edge_flip_counts.csv", flip_rows)
    csvw(OUT / "edge_flip_examples_235.csv", example_235_rows)

    # Figure: single-edge and leave-one-out contributions to log loss.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = [EDGE_LABELS[e] for e in D6]
    single = [next(r for r in rows if r["dag"] == f"single_{EDGE_LABELS[e]}") for e in D6]
    without = [next(r for r in rows if r["dag"] == f"without_{EDGE_LABELS[e]}") for e in D6]
    x = np.arange(len(labels))
    axes[0].barh(x - 0.2, [r["accuracy"] - d0["accuracy"] for r in single], height=0.35, label="Δ accuracy", color="#2c7fb8")
    axes[0].barh(x + 0.2, [r["log_loss"] - d0["log_loss"] for r in single], height=0.35, label="Δ log loss", color="#f0a04b")
    axes[0].set_yticks(x); axes[0].set_yticklabels(labels); axes[0].set_title("Single edge added to D0")
    axes[0].axvline(0, color="black", linewidth=0.8); axes[0].legend(fontsize=8); axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(x - 0.2, [r["accuracy"] - baseline["accuracy"] for r in without], height=0.35, label="Δ accuracy", color="#2c7fb8")
    axes[1].barh(x + 0.2, [r["log_loss"] - baseline["log_loss"] for r in without], height=0.35, label="Δ log loss", color="#f0a04b")
    axes[1].set_yticks(x); axes[1].set_yticklabels(labels); axes[1].set_title("Edge removed from D6-waist")
    axes[1].axvline(0, color="black", linewidth=0.8); axes[1].legend(fontsize=8); axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("DAG edge ablation (54k three-fold OOF). Left: single edge added to D0 (negative log-loss change = improvement). "
                 "Right: edge removed from D6 (positive log-loss change = worsening).", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "edge_ablation.png", dpi=170)
    plt.close(fig)

    config = {
        "status": "completed_diagnostic",
        "experiment": "V0.4-06 DAG edge ablation and direction study",
        "features": NAMES,
        "discretization": "FI-MDL 2-5 states, max_states=5",
        "alpha": 1.0,
        "baseline_dag": "D6_waist",
        "edges": {f"E{i+1}": EDGE_LABELS[e] for i, e in enumerate(D6)},
        "dataset": "fixed 54,000-image training subset",
        "folds": 3,
        "seed": core.SEED,
        "official_test_used": False,
        "note": "Single-edge DAGs add one edge to D0; without_* removes one edge from D6; reversals keep one feature parent per node.",
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "status": "completed",
        "baseline": baseline,
        "D0": d0,
        "edge_contributions": edge_rows,
        "direction_comparison": direction_rows,
        "score_effects": score_rows,
        "flip_counts": flip_rows,
        "examples": example_rows,
        "examples_235": example_235_rows,
        "official_test_used": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("baseline", "D0", "edge_contributions")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
