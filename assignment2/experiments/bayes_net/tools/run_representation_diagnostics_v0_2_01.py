from __future__ import annotations

import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "assignment2-data" / "assignment2-data" / "mnist"))
sys.path.insert(0, str(ROOT / "src"))
from mnist_loader import load_mnist
from bayes_net_features import FEATURE_NAMES, extract_continuous_features

OUT = ROOT / "experiments" / "bayes_net" / "v0_2" / "representation_diagnostics"
VIZ = OUT / "visualizations"
OUT.mkdir(parents=True, exist_ok=True); VIZ.mkdir(exist_ok=True)

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def grid(images, titles, path, cols=5, cmap="gray"):
    rows = int(np.ceil(len(images)/cols)); fig, ax = plt.subplots(rows, cols, figsize=(2.1*cols, 2.5*rows))
    ax = np.atleast_1d(ax).ravel()
    for a, im, title in zip(ax, images, titles): a.imshow(im, cmap=cmap, vmin=0, vmax=255); a.set_title(title, fontsize=8); a.axis("off")
    for a in ax[len(images):]: a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

def main():
    X, y, _, _ = load_mnist(str(ROOT / "assignment2-data" / "assignment2-data" / "mnist"))
    split = np.load(ROOT / "assignment2-data" / "assignment2-data" / "mnist" / "splits" / "train_indices.npy")
    X54, y54 = X[split], y[split]
    oof = np.load(ROOT / "experiments" / "bayes_net" / "failure_analysis_v0_1" / "oof_predictions.npz")
    original = oof["original_index"]; y_oof = oof["y"]; disc = oof["discrete_oof"]
    assert np.array_equal(y54, y_oof), "OOF label order does not match fixed training split"

    c64 = extract_continuous_features(X54, threshold=64)
    c128 = extract_continuous_features(X54, threshold=128)
    fg64 = (X54 >= 64).sum(axis=(1,2))/784; fg128 = (X54 >= 128).sum(axis=(1,2))/784
    rows=[]
    for j,n in enumerate(FEATURE_NAMES[:6]): rows.append({"feature":n,"corr_total_ink_T64":float(np.corrcoef(c64[:,j],fg64)[0,1]),"corr_total_ink_T128":float(np.corrcoef(c128[:,j],fg128)[0,1])})
    write_csv(OUT/"feature_total_ink_correlations.csv", rows, list(rows[0]))

    thr_rows=[]
    for i in range(len(X54)):
        r={"oof_row":i,"original_train_index":int(original[i]),"label":int(y54[i])}
        for prefix, arr, fg in (("T64",c64,fg64),("T128",c128,fg128)):
            rr, cc = np.where(X54[i] >= int(prefix[1:]))
            r[f"{prefix}_foreground_ratio"]=float(fg[i]); r[f"{prefix}_aspect_ratio"]=float(arr[i,6]); r[f"{prefix}_hole_count"]=int(arr[i,9]); r[f"{prefix}_bbox_width"] = int(np.ptp(cc)+1) if len(cc) else 0; r[f"{prefix}_bbox_height"] = int(np.ptp(rr)+1) if len(rr) else 0
        thr_rows.append(r)
    write_csv(OUT/"threshold_stability.csv", thr_rows[::max(1, len(thr_rows)//1000)], list(thr_rows[0]))
    # Keep the full table compactly as an npz; CSV holds only representative rows below.
    np.savez_compressed(OUT/"threshold_features.npz", original_train_index=original, y=y54, continuous_T64=c64, continuous_T128=c128, foreground_T64=fg64, foreground_T128=fg128)

    # Representative collision groups from the frozen OOF encoding.
    keys=[" ".join(map(str,row)) for row in disc]
    counts={k:sum(1 for z in keys if z==k) for k in set(keys)}
    groups=[]
    for k,n in sorted(counts.items(), key=lambda kv:-kv[1]):
        idx=np.flatnonzero(np.array(keys)==k); labs=sorted(set(map(int,y54[idx])))
        if len(labs)>=3 and (k.startswith("0 0 0") or k.startswith("2 2 2") or len(groups)<4): groups.append((k,idx,labs))
        if len(groups)==4: break
    collision_rows=[]
    for gi,(key,idx,labs) in enumerate(groups,1):
        chosen=[]
        for lab in labs[:5]: chosen.append(idx[np.flatnonzero(y54[idx]==lab)[0]])
        for oi in chosen:
            row={"group":gi,"key":key,"oof_row":int(oi),"original_train_index":int(original[oi]),"label":int(y54[oi])}
            for j,n in enumerate(FEATURE_NAMES): row[n]=float(c128[oi,j])
            collision_rows.append(row)
        grid([X54[i] for i in chosen], [f"idx {original[i]} | y={y54[i]}" for i in chosen], VIZ/f"collision_group_{gi}.png")
    if collision_rows: write_csv(OUT/"collision_analysis.csv", collision_rows, list(collision_rows[0]))

    pairs=[(7,1),(2,0),(3,2),(6,9),(5,2)]
    err=[]
    pred=oof["D1_pred"]
    for a,b in pairs:
        pool=np.flatnonzero((y54==a)&(pred==b)); good=np.flatnonzero((y54==a)&(pred!=b))
        sel=list(pool[:3])+list(good[:2])
        for i in sel: err.append({"true":a,"pred":b,"kind":"error" if pred[i]==b else "correct_control","oof_row":int(i),"original_train_index":int(original[i]),"top_density":float(c128[i,0]),"bottom_density":float(c128[i,2]),"aspect_ratio":float(c128[i,6]),"hole_count":int(c128[i,9]),"discrete_key":" ".join(map(str,disc[i]))})
        if sel: grid([X54[i] for i in sel], [f"idx {original[i]} y={y54[i]} p={pred[i]}" for i in sel], VIZ/f"confusion_{a}_to_{b}.png")
    write_csv(OUT/"error_analysis.csv", err, list(err[0]))

    config={"dataset":"official MNIST training set only","fixed_split":"54,000 training indices; no validation/test","feature_source":"src/bayes_net_features.py","thresholds":[64,128],"oof_source":"failure_analysis_v0_1/oof_predictions.npz","oof_encoding":"frozen three-fold training-fitted quantile states","models_trained":False,"dag_changed":False}
    (OUT/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    summary={"sample_count":int(len(X54)),"collision_groups":len(groups),"collision_group_keys":[g[0] for g in groups],"threshold_hole_count_changed":int(np.sum(c64[:,9]!=c128[:,9])),"threshold_foreground_ratio_mean":{"T64":float(fg64.mean()),"T128":float(fg128.mean())},"notes":["Continuous-vs-discrete attribution must be checked per OOF fold; frozen OOF states were not remapped.","Images are regenerated from original MNIST indices."]}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
