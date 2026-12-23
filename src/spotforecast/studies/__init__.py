"""The studies of stage B of model v4 (ROADMAP.md, section "Model v4"): the shared training decisions, each measured
with LightGBM (B2 also with LEAR) in the walk-forward over the validation year with the rules of phase 4.

- selection: the feature groups (B1), forward and backward selection;
- transforms: the transformation of the target (B2), asinh and the long-term seasonal component;
- retraining: the weighting of the training days and the retraining interval (B3).

Each is run by a script: scripts/select_features.py, scripts/transform_target.py, scripts/retraining.py.
"""
