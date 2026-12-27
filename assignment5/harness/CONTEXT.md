# Assignment 5 Context

## Scope and evidence

- Separate [Linux CPU checks](../results/01_pipeline/linux_cpu.md) passed 5/9 with 8 threads and 7/9 with 6 threads. Only MLP seeds 0 and 2 miss in the latter run. The original Windows submission and self-audit remain unchanged. Use `cpu_probe.py` to compare the first update before attributing discrepancies to package versions.

- Follow the course handout. See [README](../README.md) for commands and [pipeline checks](01_pipeline_管线核验/STAGE.md) for verification. Project standards are pinned in [SOURCE.json](SOURCE.json) at commit 9f967d5b03cbd0290c7de575f1306ad5d65f6f75.
- The [self-audit](../results/self_audit.json) passes 12 of 13 checks, 92/100. The goal of 98 is unmet. The only failure is the published per-seed tolerance. Keep the scoring, seeds and validation-only checkpoint selection fixed.
- All nine accuracies pass. MLP seed 2, CNN seeds 0 and 2, and all ViT seeds miss the macro-F1 tolerance. [Differences](../results/reproduction_check.json) include per-class means computed from confusion matrices. The upstream per_class_recall field contains F1.
- The unmodified course CLI matches the local MLP seed 2 trace and final metrics. Both score 0.428037 versus 0.4615 published. Python 3.12 reproduced the same score. A 24-thread diagnostic gave 0.433364. Do not search for favorable test scores. Locating the first divergence needs the publisher's epoch logs and execution details.

The [cross-check](../results/01_pipeline/reference_diagnosis.json) uses the upstream model, preprocessing, prediction and metrics on all nine local checkpoints. All test probabilities and confusion matrices match. On one fixed training batch, switching CPU threads from 8 to 24 changes some MLP and ViT weights after one update. The CNN update is unchanged. This does not identify the publisher’s environment. The six-model ensemble is an exploratory validation-only comparison.

## Supplementary experiments

- The [weighted CNN](../results/04_extensions/weighted_cnn_s0/metrics.json) is separate from the 22 original runs. Seed 0, 40 epochs, inverse training frequencies and label smoothing 0.1 gave 153/223 correct mel predictions, while 423 nv images were classified as df. Accuracy fell from 76.76% to 42.94%. Do not replace the ordinary CNN.
- [Operating points](../results/04_extensions/screening.json) compare the frozen validation cutoff at 90% sensitivity to 0.5, separately for each model and seed. On average, CNN flagged 820.7 of 2,005 images, with 15.7 false negatives and 613.3 false positives. These are image-level teaching results.
- [Occlusion](../results/04_extensions/occlusion.json) covers all validation images, with black and blurred replacements for top, random, center and reflected regions. Flips were added after observing a reversal for CNN black masks. Sensitivity to masking does not establish lesion localization.

## Reproduction

The 22 canonical CPU runs use Python 3.13.12, PyTorch 2.9.1+cpu, 8 computation threads and 4 training workers. See [environment](../results/environment.json). The long-lived process used [training_snapshot.py](../references/training_snapshot.py), preserved for its [source hash](../results/01_pipeline/execution_provenance.json). The current entry point adds memory sampling and explicit constructor metadata. [Equivalence check](../results/01_pipeline/final_training_equivalence.json) covers initialization and the first training epoch.

Keep the local course package and runs/03_reference_environment. Earlier GPU diagnostics and temporary exports were removed. Document generation reads the 9 main, 13 ablation and 1 weighted CNN exports, with the additional summaries in results/04_extensions. Training histories, checkpoint hashes and sample selections are checked against local runs. Inference timing comes from preds/*.metrics.json. Rebuild documents after a separate inference run.

All 32 reviewed image hashes match [visual_review.json](../results/visual_review.json). Recheck changed images before updating the review. Read [report](../report.md) for metrics and attribution, and [discussion](../analysis.md) for interpretation.
