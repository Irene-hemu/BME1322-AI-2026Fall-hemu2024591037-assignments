# Pipeline verification

## Objective
Meet the complete course handout and reach an evidence-supported self-review near 98/100.

## Current State
The reusable implementation, figure/report generators and requirement audit exist. Canonical CPU experiments use the handout dependency versions and are still running. Revalidate live sessions and current files; CONTEXT contains the latest execution pointers.

## Findings
- Corrected the course per_class_recall field: upstream computes F1, project computes recall.
- Persistent worker reuse preserves all augmentation tensors, labels and parent RNG states over three epochs.
- Preliminary inference checks pass batching, repeated CSV and training/inference consistency.
- Grad-CAM passes an independent GAP-linear identity; BN offset removal explains structured zero-input maps.
- PyTorch/environment changes affect published reference matching. Upstream-function executions reproduce this implementation in the same environment; published tolerance failures remain explicitly recorded.

## Open Issues & Next Actions
Finish all canonical runs, evaluate all nine checkpoints, inspect all figures, write the four discussions and per-image observations, then run the full audit. Do not award missing points or report a final score prematurely.

## References
- harness/CONTEXT.md
- results/01_pipeline/
- runs/03_reference_environment/
- references/training_snapshot.py
