# Assignment 5 Context

## Objective
Complete the course handout under the downloaded agent-standards and reach an evidence-supported self-review near 98/100. Do not alter the rubric, select favorable test results, or hide failed requirements.

## Current State
- All 22 canonical runs are complete: 3 models x 3 seeds, 9 reduced-data runs, wide MLP, no-position ViT, border CNN and center CNN.
- Canonical environment: torch2.9.1+cpu, torchvision0.24.1+cpu, numpy2.5.4, sklearn1.9.1, Pillow13; Python3.13.12, Windows, CPU8 compute threads and 4 data workers.
- Fresh main.py --stage all completed successfully (session 37630, exit 0), reusing complete runs. report.md, analysis.md, attribution_notes.md, predictions and all exports exist.
- All 31 figures were visually inspected; their hashes match results/visual_review.json.
- Full audit is 92/100: 12/13 categories pass. The only failure is published per-seed reference tolerance: mlp_s2, cnn_s0, cnn_s2 and all three ViT macro-F1 values exceed +/-0.015. All accuracy checks pass. Scores are project self-audit values, not instructor grades.

## Final Reference Diagnostic
Original course baselines.py CLI finished unchanged, session30030 exit0. CPU8 OMP/MKL threads, original nonpersistent DataLoaders, source SHA verified. All40 printed training losses and validation F1 scores match canonical MLP seed2. Confusion matrix, six test metrics and best validation F1 are exactly equal. Test F1=.42803660297835505 vs published .4615 (delta=-.0334633970).
Evidence: results/01_pipeline/reference_unmodified_comparison.json, command sidecar, original JSON and stdout. No active training jobs remain. Recheck with reference_audit.py --compare-unmodified (no training); the CLI verifies source SHA, complete epochs1-40, printed loss/F1 at four decimals, and full-precision final metrics. This recheck passed after the handout tolerance was independently reconfirmed.

## Remaining Blocker
The requested near98 self-audit remains unmet: actual92/100. The unmodified upstream script itself misses the published tolerance in this environment. Do not change rubric or tune against test outcomes. Further diagnosis needs the teacher's original execution environment or epoch logs; an optional question is already pending, with no response. Reports and audit must retain this discrepancy.

## Verified Findings
- Data is exactly the official DermaMNIST file: 19,725,078 bytes, MD5 0744692d530f8e62ec473284d019b0c7. See data_integrity.json and references/dataset_manifest.json.
- The supplied per_class_recall field actually computes F1. Project recall is corrected and independently checked against confusion matrices.
- Persistent worker reuse preserves augmented tensors, labels and parent RNG states across the tested trace. Windows startup overhead is removed without changing the canonical sampling stream. See loader_equivalence.json.
- Direct upstream model/train functions reproduce canonical MLP seed0 and seed2 in the same 8-thread environment. Python3.12 and 3.13 give identical seed2 results. A 24-thread default diagnostic gives .4333636, still outside published tolerance. Do not sweep thread settings looking for favorable test metrics.
- Reference/global RNG couples initialization to sampling, so different architectures see different shuffled orders under the same seed. This is disclosed and follows the supplied reference. See data_order_probe.json.
- Every main checkpoint passes repeat-CSV MD5, batch-size error <1e-6, probability/CSV contract, training-inference consistency and relevant Grad-CAM identities. Independent main.py --stage infer completed with exit 0; all nine CSV hashes and all checkpoint hashes remained unchanged (infer_stage_check.json).
- CNN zero-input maps become constant after BN-offset removal; raw black-image maps become constant with replicate padding. See the seven-class controls in cnn_zero_input_check.json.
- No-position ViT F1=.5620 vs full seed0 .5596. Patch permutation verifies invariant classification and equivariant rollout. All six extra maps are inspected.
- Border accuracy .6973 vs majority .6688; image-level paired bootstrap difference CI [.0115,.0454]. Center accuracy .7641 vs full CNN seed0 .7676. Interpret peripheral information association rather than proving pure background leakage.
- Recovery selects the latest complete matching attempt, preserves incomplete attempts and increments new attempt numbers. Short/different settings cannot replace formal runs. See recovery_check.json.

## Provenance and Organization
- Canonical runs: runs/03_reference_environment; model weights/raw log.csv are ignored by Git.
- Selected results: results/02_main and results/03_ablations. The exported config records source_run. Earlier torch2.11/GPU runs remain local environment diagnostics and are excluded from formal tables.
- The long-lived CPU process loaded references/training_snapshot.py, whose SHA matches its first run. Current train.py adds memory sampling, explicit constructor metadata and recovery allocation. Final smoke verifies identical initialization/RNG and first-epoch loss/validation/LR. See final_training_equivalence.json.
- During development, old cached module imports stopped the first derived stage after all training finished; a fresh full invocation succeeded. No canonical training result was discarded or rerun to fit reference values.
- Standards source: https://github.com/Irene-hemu/agent-standards at commit 9f967d5b03cbd0290c7de575f1306ad5d65f6f75. SOURCE.json records six unchanged downloaded-file hashes; CONTEXT and stage notes are project-specific.
