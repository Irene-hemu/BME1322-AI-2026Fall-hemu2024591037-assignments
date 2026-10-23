# Shared Bayesian-network feature definitions

This directory contains the single source of truth used by V0.3 feature
experiments.

## Version boundary

The files under `experiments/bayes_net/v0_2/` and the historical V0.2 tool
scripts remain frozen. They are not rewritten to import this module, because
changing their imports could alter reproducibility of the archived workflow.

`features_v0_3.py` currently contains `v02_compatible_bulge`, an exact copy of
the historical U/L calculation. It exists as a compatibility reference for
V0.3 and as the baseline against which revised definitions will be compared.

Future V0.3 feature definitions must use distinct function and feature names.
They must not overwrite the V0.2 names or silently change the V0.2 formulas.
