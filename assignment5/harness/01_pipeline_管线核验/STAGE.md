# Pipeline verification

All 23 CPU runs and 32 figure checks are complete. See [current context](../CONTEXT.md) for the protocol and the unresolved six per-seed macro-F1 discrepancies.

- First-epoch comparison against the course functions covers all nine runs. The full, unmodified course CLI trace covers MLP seed 2. [ViT seed 2](../../results/01_pipeline/reference_vit_s2_cpu.json) was replayed in Python 3.12 with the upstream training function and persistent workers. All 40 printed epoch pairs and 56 state tensors match.
- Repeated inference checks batch size, CSV identity, training predictions and saved labels. Per-run verification.json sits beside calibration.json. Class recall is checked against the confusion matrix.
- Evaluation includes validation-only cutoff selection, paired macro-F1 intervals and 32-image rollout permutation checks.
- Supplementary checks cover weighted loss and gradients, threshold selection for ten checkpoints and twelve occlusion contrasts on 1,003 validation images. The course comparison uses only the original nine main runs.
- Submission paths and commands are in [README](../../README.md). Raw data and runs remain local.
