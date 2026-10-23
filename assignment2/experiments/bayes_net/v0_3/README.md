# MNIST Bayesian Network V0.3

V0.3 is the research continuation of the frozen V0.2 model. The first phase
studies the mathematical definition of the upper/lower contour features and
their ability to distinguish digits 2, 3, and 5.

## Reproducibility boundary

V0.2 code and results under `experiments/bayes_net/v0_2/` are frozen. V0.3
must write new scripts, configurations, diagnostics, and results under this
directory.

Shared feature code is located at
`experiments/bayes_net/common/features_v0_3.py`.

The function `v02_compatible_bulge` reproduces the historical U/L definition
with threshold 64, three valid-row groups per half, median left/right
boundaries, foreground-box-width normalization, and the fewer-than-six-row
fallback. Revised V0.3 definitions must receive new names and be evaluated as
feature replacements rather than silently changing the compatibility function.

## Planned order

1. Verify compatibility with the frozen U/L definition.
2. Inspect boundary trajectories and the separate left/right deviations on
   representative 2, 3, and 5 images.
3. Define the smallest plausible replacement while keeping at most 12
   features.
4. Compare the replacement against the frozen H04 representation using
   training-internal validation only.

No V0.3 experiment is defined by this README alone; an experiment must record
its feature definition, threshold, discretization, structure, and validation
protocol in its own configuration file.
