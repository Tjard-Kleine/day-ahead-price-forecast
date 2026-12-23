"""Model v3 of phase 3 (ROADMAP.md): the mean of LightGBM (configs/lgbm_v3.toml) and the LSTM (configs/lstm_v3.toml),
3 seeds each, refitted at the start of every month on all days before it. It stays in the repository as the reference
of model v4 (member forecasts in C5, the live test in E2). The code of its development (feature selection, tuning,
models v1 and v2) is in the tag phase-3 of the repository.

- training: the LSTM trained for a fixed number of epochs, and its forecasts;
- walk_forward: the forecasts of a period with monthly refits, as in live operation;
- final: the report of the single evaluation on the test period and the export of the models trained on all days.
"""
