# Roadmap

Working plan from the first trained LSTM to a tested day-ahead price forecast. Status: 2026-12-25.

## Where things stand

| Phase | Model | Data and inputs | Test |
|---|---|---|---|
| 1 | v1: LSTM + Ridge | course data, measured values of day D as perfect forecasts | Q1 2025: MAE 13.9 (`reports/v1/test_results.md`) |
| 2 | v2: LightGBM | SMARD, real day-ahead forecasts, prices of the neighbours | April 2025 to October 2026: MAE 16.9, broke down with the price rise of 2026 |
| 3 | v3: LightGBM + LSTM, refitted monthly | as v2 plus gas and CO₂ prices | same period: MAE 13.5 (`reports/v3/test_results_v3.md`); results, comparison with v2 and explanation in `notebooks/v3/` |
| 4 | v4: LightGBM and NBEATSx, combined online (BOA), LightGBM alone in the hours in which the quantiles reach an extreme price; quantiles and the probabilities of spikes and negative prices (LEAR and the temporal hierarchy D2 were tested and not chosen) | as v3 plus ENTSO-E data (the margin from outages and capacities, the forecast residual load of six neighbouring zones) and the ramp of the residual load (B1; the Swiss price of day D, marginal costs and a corrected load forecast were tested and not chosen) | in development: stages A to D done (2026-12-25), validation year April 2024 to March 2025 MAE 11.42 (v3 on the same year 12.74); next stage E, the freeze and the live test on the days from 29 October 2026; the whole plan is the last section, "Model v4", below the line |

**Clean-up of 2026-12-22.** At the start of phase 4 the repository was reduced to what models v3 and v4 need (section
"Clean-up of the repository" under "Model v4"). The code, configs, notebooks and models of phases 1 to 3 are kept in the
git tag `phase-3`; **commands, scripts and paths of phases 1 to 3 in this journal refer to that tag**. On the main
branch the reports are in `reports/v1/` to `reports/v3/`, the notebooks in `notebooks/v1/` to `notebooks/v3/`, the
exported model v3 in `models/v3/`.

The rest of this section is the state of phase 1.

Day-ahead task: at 12:00 on D-1 the 24 prices of D are forecast, with the measured values of day D (weather, wind, solar, residual load) as perfect forecasts.

**Final result on the test split Q1 2025** (89 days, evaluated once, `reports/test_results.md`), errors in €/MWh:

| Forecast | MAE | RMSE | Median error | Hours within 10 / 20 €/MWh |
|---|---|---|---|---|
| Day D-1 | 29.0 | 45.3 | 17.7 | 33 % / 54 % |
| Ridge | 15.6 | 24.8 | 11.7 | 43 % / 74 % |
| LSTM, mean of 3 seeds | 15.5 | 24.1 | 10.7 | 48 % / 73 % |
| **Final model: LSTM mean + Ridge** | **13.9** | **22.9** | **9.5** | **52 % / 78 %** |

The final model halves the error of day D-1 (−52 %) and beats Ridge by 1.7 €/MWh (−11 %); both differences are significant (Diebold-Mariano, p ≤ 0.0001).

Validation split Q4 2024 (91 days), errors in €/MWh:

| Model | MAE | RMSE |
|---|---|---|
| Mean of the training prices | 41.4 | 73.4 |
| Persistence (price at 23:00 on D-1) | 34.6 | 66.3 |
| Day D-1 | 37.9 | 62.9 |
| Day D-7 | 47.1 | 86.6 |
| Ridge, base features | 24.4 | 51.2 |
| Ridge, selected features | 20.4 | 48.1 |
| LSTM reference (step 3), 3 seeds | 24.39 ± 0.15 | 53.9 |
| LSTM with the training of step 4, base features | 23.55 ± 0.22 | 52.5 |
| LSTM, current config (step 5), 3 seeds | 18.68 ± 0.43 | 48.6 |
| LSTM, mean forecast of 18 runs (step 6) | 18.0 | 48.0 |
| Mean of the 18 LSTM runs and Ridge, 50/50 (step 6) | 17.5 | 47.1 |
| **Final model: mean of the 3 seeds of the current config and Ridge, 50/50 (step 6)** | **17.6** | **47.3** |

- All numbers are an upper bound for real forecasts, because the values of day D are measurements.
- The validation quarter is volatile: mean price 102.6, std 70.6, max 936 €/MWh (Dunkelflaute on 11 and 12 December 2024). These two days make up more than half of the squared error.
- The LSTM now uses the inputs of day D: the MAE grows by 15.3 €/MWh when they are shuffled, before step 5 by 6.7. Ridge with the base features: 10.5.
- The gap between training and validation grew (train MAE 11.2, val 18.7), a target for step 6.

## Rules for every experiment

1. Decide on the validation split only. The test split (Q1 2025) is used once, in step 7.
2. Change one thing at a time and train it with 3 seeds, all on Colab: CPU and GPU runs differ by about 0.2 €/MWh.
3. A change counts if the mean MAE improves by at least 0.5 €/MWh and all 3 seeds are better than the mean it is compared with. The seed noise is 0.15 to 0.43 €/MWh per run, so the difference of two means of 3 seeds varies by about ±0.2. This protects against seed noise, not against effects that only hold in Q4 2024; the test split shows those.
4. Whenever the model gets new information, compare it with Ridge on the same information (`python -m spotforecast.evaluate --run <run>` does that).
5. Every run is logged in `logs/experiments.csv`; `python scripts/compare_runs.py` shows mean ± std per configuration.

## Steps

### 0. Decide the task ✔

- [x] Task definition: **the real day-ahead task**. At 12:00 on D-1, the day of the auction, the 24 hourly prices of D are forecast. It matches the auction and the literature. Cost: one sample per day, 628 training days.
- [x] Forecast data: no real forecasts. The measured values of day D are used as perfect day-ahead forecasts.

### 1. Adapt the pipeline ✔

- [x] One window per day: the targets are the hours 00 to 23 of day D, the history ends at midnight before D. The days with a clock change are skipped.
- [x] Only what is known at 12:00 on D-1 goes in: all prices of D-1 (auction on D-2), values with a day-ahead forecast (weather, wind, solar, load) as perfect forecasts, everything else shifted by 12 hours (`_lag12`), daily prices by 24 hours (`_lag24`).
- [x] Only Spot is forecast, the other `targets` are inputs of day D. Baselines "day D-1" and "day D-7", errors per block of hours of day D.

### 2. Sanity checks ✔

`notebooks/02_sanity_checks.ipynb`: no error in the data pipeline. Findings for step 4: the training was not finished (best epoch = last), the untrained model started at 3.4 times the persistence loss, the forecasts were too smooth and used the inputs of day D too little.

### 3. New reference ✔

- [x] Current config of that time (base features, lr 1e-4, 70 epochs, MSE) with seeds 1 to 3 on Colab: **24.39 ± 0.15** €/MWh, best epochs 53 to 68 of 70.

### 4. Training fixes ✔

3 seeds each on Colab, base features:

| Configuration | Val MAE | vs 4a | Decision |
|---|---|---|---|
| Reference (step 3) | 24.39 ± 0.15 | | |
| **4a** lr 1e-3, 300 epochs, early stopping after 20 | 23.77 ± 0.28 | | ✅ −0.62, best epochs now 19 to 30 |
| 4a + **4b** zero-initialized output layer | 23.63 ± 0.16 | −0.14 | noise |
| 4a + **4c** Huber loss | 23.35 ± 0.19 | −0.42 | noise (just below 0.5) |
| 4a + 4b + 4c | 23.55 ± 0.22 | −0.22 | noise |
| 4a + **4d** bidirectional | 23.78 ± 0.21 | +0.01 | ❌ no effect, twice the compute |

- [x] 4a solved the training problem. Huber and the zero initialization have no measurable effect (Huber alone −0.42, together with the zero initialization only −0.08), but they do not hurt. They stay in the config, because all feature results were measured with them; step 6 decides on the loss again.
- [x] Bidirectional is dropped.

### 5. Features ✔

- [x] New columns: calendar (Saturday, Sunday, share of the population with a public holiday; Christmas Eve and New Year's Eve count as holidays), residual load (load − wind − solar), shifted columns (`_lag12`, `_lag24`). Generation, load and trade are hourly means in MW.
- [x] Screening of all 64 combinations of six groups (`configs/feature_selection.toml`, `scripts/select_features.py`) with Ridge and LightGBM in four rolling folds (validation Q1, Q2, Q3, Q4 2024). A group is kept if it lowers the mean MAE by at least 0.1 €/MWh and is better in at least 3 folds.
- [x] Confirmed with the LSTM (training of step 4, 3 seeds on Colab):

| Features | LSTM val MAE | vs no groups | Ridge, same information | `future_gain` |
|---|---|---|---|---|
| no groups | 23.55 ± 0.22 | | 24.4 | 6.7 |
| calendar + residual_load | 20.64 ± 0.37 | −2.9 | 21.1 | 12.1 |
| **calendar + residual_load + renewables + fuel** | **18.68 ± 0.43** | **−4.9** | **20.4** | **15.3** |

- [x] Candidate 2 is the new config in `configs/lstm.toml`. The LSTM beats Ridge on the same information by 1.7 €/MWh.

Screening results, mean MAE over the four folds in €/MWh (fold 4 = the validation split):

| Group | What it adds | Ridge | LightGBM | Verdict |
|---|---|---|---|---|
| residual_load | load − wind − solar, history and day D | −0.74, better in 72 % of the folds | −0.57, 59 %; selected first | kept |
| calendar | Saturday, Sunday, holiday share, history and day D | −0.50, 92 % | −0.21, 58 % | kept |
| fuel | gas, coal, CO₂ of the day before | −0.83, 94 % | −0.10, 54 % | kept |
| renewables | wind and solar generation of day D | −0.45, 84 % | −0.37, 66 % | kept |
| load | load of day D | −0.31, 62 % | −0.45, 61 % | dropped: residual load + renewables already contain it |
| conventional | coal and gas generation, trade, shifted by 12 h | −0.30, 83 % | +0.83, 39 % | dropped |

The numbers are the average effect of adding the group to any combination without it.

**Needs data that is not in the project:**

- [ ] More history. 628 training days are few for an LSTM. SMARD.de (Bundesnetzagentur) offers the same prices, generation and load hourly from 2015 on. The weather columns would have to come from the same source as `wind_mean`/`solar_mean`, otherwise the wind and solar generation replaces them. 2021–2022 was the gas crisis, a different price regime that only helps together with the fuel prices.
- [ ] Neighbouring countries (prices and load of FR, NL, AT, CH), via the ENTSO-E Transparency Platform (free API token).
- [ ] Real day-ahead forecasts of wind, solar and load (ENTSO-E) instead of the measured values of day D. This turns the upper bound into a realistic result and shows what perfect forecasts are worth.
- [ ] Power plant outages (REMIT unavailability, ENTSO-E or EEX Transparency). Together with the neighbouring countries they are the most likely help for the spikes, which no model foresees so far.

### 6. Tuning and model comparison

- [x] Code: `python -m spotforecast.tune` searches the hyperparameters below with Optuna (TPE). Trials that are worse than the median of the earlier ones at the same epoch are stopped after epoch 15. The first trial is the current config. Trials are stored in `logs/optuna_step6.log`, so the search continues after an interruption; they save no weights and are not added to `experiments.csv`.
- [x] Search on Colab, 50 trials (45 complete, 5 stopped early), one seed per trial: the configurations differ by 1 to 3 €/MWh, the seed noise is about ±0.4, so one seed is enough to find the good region. Not extended to 100, because the top is flat.
- Result: the 10 best trials lie within 0.15 €/MWh (18.16 to 18.31); the current config (trial 0) is 6th with 18.23. The top shares batch size 16, hidden size 256, 2 layers, dropout 0.2 to 0.45, lr 4e-4 to 1.2e-3 and a small weight decay. By Optuna's importance, weight decay (0.55) and lr (0.22) explain most of the differences, mainly because large weight decays and extreme learning rates are bad. The loss has an importance of 0: the MSE trials were bad because of their other settings, so Huber is not proven better, it just does not hurt.
- All trials ran with seed 1, which is a lucky seed for the current config: 18.23 against its 3-seed mean of 18.68. The 3-seed means of the finalists will likely be about as high, so probably none of them passes rule 3.
- [x] The 5 best trials with 3 seeds each. Near the top the trials differ by less than the seed noise, and the best of many noisy trials looks better than it is, so only the 3-seed mean counts:

| Finalist | Val MAE, 3 seeds | vs current config (18.68) | Trial value (seed 1) |
|---|---|---|---|
| Trial 28: batch 16, history 168, dropout 0.20, 2 layers | 18.38 ± 0.54 | −0.30 | 18.22 |
| Trial 18: batch 16, dropout 0.39, 3 layers | 18.41 ± 0.60 | −0.27 | 18.17 |
| Trial 44: batch 16, dropout 0.38, 2 layers | 18.48 ± 0.43 | −0.20 | 18.17 |
| Trial 22 (best trial of the search) | 18.48 ± 0.35 | −0.20 | 18.16 |
| Trial 25: batch 16, dropout 0.26, 2 layers | 18.60 ± 0.33 | −0.08 | 18.23 |

- [x] Decision: **the current config stays.** No finalist is 0.5 €/MWh better (rule 3). With 3 seeds every trial is 0.2 to 0.4 worse than with seed 1 alone, and the best trial of the search falls to 4th place. Further tuning of the hyperparameters brings nothing measurable.
- [ ] LightGBM tuned as a second model; Ridge with the selected features is the bar (20.4).
- [x] Code: `python -m spotforecast.evaluate --ensemble` averages the forecasts of the runs in `models/` that have the features of `configs/lstm.toml`. It shows three variants: the 3 seeds of the current config, all 18 runs with these features (the current config and the 5 finalists), and the mean of all of them with Ridge, with a fixed 50/50 weight so that nothing is fitted on the validation split.
- [x] Run on Colab. The ensemble is a fixed combination of existing runs and has no seed noise; it is adopted if it is at least 0.5 better than the single runs (18.68):

| Ensemble | Val MAE | vs single runs | RMSE | MAE 00–06 | 06–12 | 12–18 | 18–24 |
|---|---|---|---|---|---|---|---|
| Ridge alone | 20.4 | | 48.1 | 12.1 | 20.4 | 26.7 | 22.2 |
| LSTM, the 3 seeds of the current config | 18.4 | −0.28 | 48.4 | 8.1 | 19.6 | 25.5 | 20.5 |
| LSTM, all 18 runs with these features | 18.0 | −0.68 | 48.0 | 8.2 | 18.9 | 25.0 | 20.0 |
| **All 18 runs + Ridge, 50/50** | **17.5** | **−1.18** | **47.1** | 8.2 | 17.8 | 24.5 | 19.4 |

- LSTM and Ridge make different errors: their mean keeps the LSTM's level at night and beats both during the day. MSE (scaled) 1.45, the best so far.
- [x] "3 seeds + Ridge": **17.6** (RMSE 47.3, MSE scaled 1.46), only 0.1 behind "18 runs + Ridge" (17.5), which contains the finalists chosen on the validation split and is slightly flattered.
- [x] Decision, **the final model is frozen: the mean of the forecasts of the LSTM of `configs/lstm.toml` with the seeds 1, 2 and 3 and of Ridge, 50/50.** It is the simpler of the two, nothing in it is chosen on the validation split, and step 7 retrains 3 runs instead of 18.

| Hyperparameter | Search range | Current config |
|---|---|---|
| `lr` | 1e-4 to 3e-3, log scale | 1e-3 |
| `weight_decay` | 1e-5 to 1e-1, log scale | 1e-4 |
| `batch_size` | 16, 32, 64 | 64 |
| `forecast_history` | 168, 192, 336 hours | 192 |
| `loss` | mse, huber | huber |
| `net_params.hidden_dim` | 64, 128, 256, 512 | 256 |
| `net_params.num_layers` | 1 to 3 | 3 |
| `net_params.dropout_p` | 0 to 0.5 | 0.5 |

One seed per trial is noisy, and choosing the best of 50 trials on the same validation split flatters it. The 3-seed confirmation and finally the test split correct for that.

Done when the best model is chosen. It does not have to be the LSTM.

### 7. Final evaluation and write-up

- [x] Freeze the final model and the procedure before the test split is touched (step 6).
- [x] Code: `python -m spotforecast.final` retrains the final model on train + validation (the validation quarter holds the most recent prices and the December spikes) and evaluates it once on the test split. Without a validation split there is no early stopping: every LSTM trains for the median best epoch of the validation runs of the config and keeps its last epoch; the learning rate schedule follows the training loss. Ridge is refitted on the same data. The report goes to `reports/test_results.md`: the baselines, Ridge, the single seeds, their mean and the final model, with the error distribution and Diebold-Mariano tests against Ridge, the LSTM mean and day D-1. The final models are saved in `models/final/`, apart from the validation runs. When the report exists, the command only shows it, a second evaluation needs `--force`.
- [x] Dry run on Colab (`--dry-run`: the same procedure on train → validation, nothing saved). With a fixed 17 epochs the final model reaches **17.6** on the validation split, exactly the result of the early-stopped runs, so the procedure without early stopping works. It is also the more honest validation number, because no epoch was chosen on the validation split. Single seeds 18.7 / 18.9 / 19.2, their mean 18.5; median error of the final model 9.5 €/MWh, 52 % of the hours within 10 and 80 % within 20 €/MWh. Diebold-Mariano: the final model is more accurate than Ridge (p < 0.0001), than the LSTM mean alone (p = 0.011) and than day D-1 (p < 0.0001).
- [x] Evaluated once on the test split (Q1 2025), report in `reports/test_results.md` (committed, so the guard against a second evaluation works in every clone). The expectation written down before was a MAE of 14 to 15 €/MWh and a scaled MSE of 0.5 to 0.6:
  - **MAE 13.9 €/MWh**, slightly better than expected; RMSE 22.9, **scaled MSE 0.34**, much better than expected, because Q1 2025 had no spike like the December Dunkelflaute (RMSE only 1.6 times the MAE, on the validation split 2.7 times).
  - −52 % against day D-1 (29.0), −11 % against Ridge (15.6); Diebold-Mariano p ≤ 0.0001 for both.
  - **The LSTM alone is no better than Ridge on the test split** (15.5 against 15.6), while it was 2.0 better on the validation split. Only the combination wins clearly. The two models are complementary: the LSTM is much better at night (7.1 against 11.5), Ridge around midday (18.4 against 21.5).
  - The single seeds spread from 14.9 to 17.2 on the test split, much more than on the validation split. A single LSTM would have been a gamble; averaging the seeds and Ridge made the result robust.
  - The error distribution is the same as on the validation split (median 9.5, 52 % within 10 €/MWh); the lower MAE comes from fewer extreme hours.
- [x] Report: comparison with the baselines, error per block of hours, the distribution of the errors (median, share of hours within 10 and 20 €/MWh), Diebold-Mariano tests, the note that the inputs of day D are perfect forecasts (`reports/test_results.md`).
- [x] The model as a usable command: `python -m spotforecast.predict --date <day> [--plot]` forecasts the 24 prices of a day with the final model (the LSTMs in `models/final/`, Ridge refitted deterministically on train + validation; checked: it reproduces the Ridge of the test report exactly). It says whether the day was seen in training; only test days are honest forecasts.
- [x] Decisions: the final weights go into the repository (without optimizer state, 5.9 instead of 17.6 MB each, `scripts/export_final_models.py`, same forecasts); the dataset is not published, the README describes it; MIT license.
- [x] Final models copied from Drive to `models/final/`, optimizer state removed (5.9 MB each), checked: they reproduce the test report exactly (final model 13.9, LSTM mean 15.5, Ridge 15.6). Figures in `reports/figures/`: forecasts of four test days and the error per hour of the day.
- [x] Repository renamed to `Tjard-Kleine/day-ahead-price-forecast`.
- [x] `notebooks/03_results.ipynb` rebuilt as the detailed result report, in the style of the README figures: overview of all forecasts (with bias), the whole test quarter hour by hour, day by day, per hour of the day, per weekday and price level, the error distribution, why the ensemble works, six single days. Findings: the two parts have opposite biases (LSTM +5.4, Ridge −4.2, final model +0.6 €/MWh) and each is better on about half of the days; the 66 hours above 200 €/MWh are forecast 53 €/MWh too low on average.
- [x] Clean-up of unused code: `src/spotforecast/plotting.py` (plotly helpers of the old results notebook; plotly removed from the dependencies), `scripts/feature_importance.py` (replaced by `scripts/select_features.py`; its check was removed from `notebooks/02_sanity_checks.ipynb`, which now notes that its outputs show the state of step 2), `list_to_time` in `preprocessing.py`, an unused import in `train.py`, and the old local runs in `models/` and `logs/`.
- [ ] Optional: probabilistic forecasts (e.g. the 10 %, 50 % and 90 % quantiles), which show when the model is unsure, e.g. before a Dunkelflaute.

How to read the MAE (Ridge with the selected features on the validation split, MAE 20.4; the LSTM is about 10 % better): the median error is 11.8 €/MWh, 44 % of the hours are within 10 €/MWh and 73 % within 20. Without the spike days 11 and 12 December the MAE is 16.9, on these two days 173. By price level: 11 to 14 €/MWh for prices between 50 and 150, 77 above 150, 21 below 50.
- [x] README (task, data, model, development, results, limitations, usage), MIT LICENSE, tests against leakage (`python -m pytest tests`: windows end before their forecast day, splits do not overlap, the scaler sees only training rows, lags and calendar are correct; the tests that need the dataset are skipped without it).

## Phase 2: model v2 with public data and real forecasts

Model v1 is good on normal days; its weak spots are price spikes, and it used measured values of the forecast day instead of real forecasts. Phase 2 builds model v2 on public data with the real day-ahead forecasts.

**Rule:** the test split Q1 2025 is used up. Its spike days (15 and 20 January 2025) must not guide the new features, otherwise it can no longer measure a new model honestly. Model v2 is evaluated once on a new, untouched test period. The result of phase 1 (13.9 €/MWh) stays the honest result of model v1.

### Decisions

- **Goal: a realistic model.** Only what is known at 12:00 on D-1: the prices of D-1, the day-ahead forecasts of the transmission system operators for D-1 and D, measured values shifted by 12 hours, the calendar. The metric stays the MAE.
- **Data: SMARD.de** (market data under CC BY 4.0, attribution "Bundesnetzagentur | SMARD.de"). `data/raw/smard.parquet` is committed as a fixed snapshot, its download cache is not.
- **Fuel prices** (gas, coal, CO₂) are not on SMARD: v2 starts without them; they can be added later if a free source is found.
- **Splits** (`configs/data_smard.toml`): training October 2018 to March 2024 (1989 days), validation April 2024 to March 2025 (363 days, every season), test April 2025 to the end of the data (573 days), untouched until the final evaluation.
- **26 June 2024** is no training target (`exclude_days`): on 25 June 2024 a technical failure at EPEX SPOT partially decoupled its markets from the European day-ahead market coupling (SDAC); the German price averaged 492 €/MWh on 26 June and reached 2326 €/MWh, no market outcome of supply and demand. To cite in the README: a primary source such as the EPEX SPOT communication or the SDAC incident report.

### Spike analysis (training and validation data of phase 1, 2023 to 2024)

- Spikes are rare and come in episodes: about 57 hours above 300 €/MWh in two years, mainly September 2023, late-summer evenings 2024 and the Dunkelflaute in November and December 2024. Most of them are in the evening (16:00 to 20:00).
- The residual load does not explain them alone: in its top 10 % only 84 of 1755 hours are above 250 €/MWh.
- Compared with other hours of high residual load, the spike hours have less wind (3.1 against 7.4 GW), twice the imports (11.7 against 5.8 GW), more gas, oil and pumped storage, but **less lignite and hard coal** (11.7 against 13.5 and 6.4 against 7.4 GW). The gas price is the same (43 against 42 €/MWh). This points to unavailable power plants and to the situation in the neighbouring countries.
- [ ] Research the causes of the Dunkelflaute spikes of November and December 2024 (Bundesnetzagentur, SMARD articles, press; was capacity withheld?).

### Steps of model v2

- [x] **V1. Data.** `python -m spotforecast.data.smard` downloads hourly data from October 2018 to today into `data/raw/smard.parquet` (70,820 hours, 49 columns, about 20 minutes; SMARD's download center gives at most 14 days per file, so the module uses the JSON interface behind its charts, one week per request, cached in `data/raw/smard/cache/`; a later run only fetches new weeks). Price, load, all generation types, the day-ahead forecasts for Germany and Austria, the prices of the 11 neighbouring bidding zones, the commercial net export in total and per border, the installed wind and solar capacity. Every column, its meaning and what is known at 12:00 on D-1 is in `data/README.md`. Not on SMARD: weather, fuel prices, load and generation of the neighbouring countries (ENTSO-E).
  - Checked against the course data (November and December 2024): the price is identical, the load practically identical, generation correlates with 0.9999 to 1.0 with small level differences (gas about 1 GW, probably later revisions), so v2 uses SMARD only. SMARD's residual load is load − wind − solar, the definition of the pipeline; its forecast residual load is the same from the forecasts.
  - Gaps: the exchange with Belgium and Norway is 0 before their interconnectors (ALEGrO November 2020, NordLink December 2020); SMARD's total net export has gaps of up to three months in 2019 and 2020, so it is the sum of the borders (equal to SMARD's own total in all but 14 of 52,002 hours); the Polish price starts on 20 November 2019; a few single days of forecasts are missing and filled by the pipeline. Since October 2025 the auction sets quarter-hour prices; SMARD's hourly price is their mean (checked).
- [x] **V2. Pipeline.** `configs/data_smard.toml` and `configs/lstm_v2.toml`, a first model config with only what is known at 12:00 on D-1 (measured values shifted by 12 hours, the forecasts and the calendar as inputs of day D). `train`, `evaluate`, `tune`, `select_features` and `compare_runs` take `--config lstm_v2`; runs without a `data` key keep using the course data, so model v1 is still reproduced exactly. A test checks that the v2 config uses no measured value of day D.
  - First realistic numbers on the validation year: day D-1 31.1 €/MWh, **Ridge with the real forecasts 16.3**, Ridge with the measured values of day D (the perfect forecasts of phase 1) 16.7. **The real forecasts are not worse**: the auction sets the price from the forecasts, not from the later measurements. If model v2 confirms this, the README statement that v1 is an upper bound for real forecasts has to be revised.
- [x] **V3. Sanity checks** of the SMARD data (`notebooks/04_sanity_checks_v2.ipynb`, training and validation period only): all passed. Alignment of history and targets; every forecast correlates best with the measurement of the same hour (no time shift in SMARD); the 12-hour shift is exact and the information set holds; the forecast errors change only gradually over the years (the solar error grows with the capacity); the untrained model equals persistence and memorizes a batch.
  - Finding: **in the SMARD data 26 June 2024 has normal prices** (mean 103 €/MWh, almost the same as Austria); the decoupled prices up to 2326 €/MWh are only in the course data. Most likely there were two prices on that day, that of the decoupled EPEX SPOT auction (course data) and that of the European market coupling (SMARD); to be checked with the primary source. The day does not change the v2 validation numbers, so `configs/lstm_v2.toml` has no `exclude_days`; for v1 the exclusion stays right.
- [x] **V4. Feature selection** with Ridge and LightGBM, run locally (about 45 minutes; log `logs/select_features_v2.log`, results `logs/feature_selection_v2.csv`): `configs/feature_selection_v2.toml`, the base (price and forecast residual load) plus 7 groups (calendar, the single forecasts of load, wind and solar, the measured residual load shifted by 12 h, conventional generation shifted by 12 h, the prices of 7 neighbours of D-1, the net export shifted by 12 h, the Austrian forecasts), all 128 combinations, validated in the four quarters of the validation year; the script saves after every combination and continues after an interruption.

| | Ridge | LightGBM |
|---|---|---|
| Base only | 16.12 | 14.78 |
| Best combination | 15.78 (−0.34) | 13.81 (−0.97) |
| Forward selection (≥ 0.1 €/MWh, ≥ 3 of 4 folds) | no group | neighbour prices (−0.52), Austria (−0.36) → 13.90 |

| Group, average effect when added | Ridge | LightGBM |
|---|---|---|
| neighbour_prices | −0.19, better in 75 % of the folds | **−0.43, 91 %** |
| austria | +0.36, 33 % | −0.23, 69 % |
| forecast_details | −0.17, 70 % | −0.05, 50 % |
| measured_lag12, conventional_lag12 | −0.09 each | +0.03, −0.03 |
| calendar, net_export_lag12 | −0.04, −0.01 | +0.01, −0.02 |

  - **The groups matter much less than in phase 1**: the base already holds most of the information. Only the neighbours' prices of D-1 help robustly. The calendar, a strong group in phase 1, adds nothing any more; its effect is apparently already in the load forecast.
  - **LightGBM beats Ridge clearly** (14.8 against 16.1 with the base), unlike in phase 1: with almost 2000 training days the trees can learn the nonlinear merit order. LightGBM is a candidate for the v2 ensemble.
- [x] **V5. LSTM** on Colab: three candidates with the training settings of phase 1, 3 seeds each (the base; base + neighbour_prices + austria, the choice of LightGBM; base + calendar + forecast_details + measured_lag12, the starting config of V2). For a fair comparison Ridge and LightGBM were then trained on the same training split (until March 2024) and evaluated on the whole validation year like the LSTM; the numbers of V4 come from expanding folds and are not comparable with these.

| Features (MAE on the validation year, €/MWh) | LSTM, 3 seeds | Ridge | LightGBM, 1 seed |
|---|---|---|---|
| Base (price, forecast residual load) | **15.83 ± 0.21** | 16.56 | 15.16 |
| + calendar, forecast_details, measured_lag12 | 15.97 ± 0.02 | 16.25 | 15.15 |
| + neighbour_prices, austria | 17.06 ± 0.40 | 16.89 | **14.12** |

  - **The base wins among the LSTMs**: neither group set is better, so `configs/lstm_v2.toml` keeps the base. With the neighbours' prices the LSTM overfits, its best epoch is about 9.
  - **LightGBM is the best model of v2**: 0.7 €/MWh better than the LSTM with the same base, 1.7 better with the neighbours' prices and Austria (RMSE 29.2 against 30.6 of the LSTM base). Ridge stays 0.7 behind the LSTM.
  - LightGBM is now a model of the package (`fit_lgbm`, `predict_lgbm` in `src/spotforecast/models/baselines.py`); the feature selection uses the same functions and reproduces its numbers exactly.
- [ ] **V6. Ensemble and final evaluation**. LightGBM leads now; checked on the validation year was whether the mean with the LSTM seeds (and Ridge) beats LightGBM alone by at least 0.5 €/MWh, with fixed equal weights so that nothing is fitted on the validation year.
  - `configs/lgbm_v2.toml`: LightGBM with the base, the neighbours' prices and the Austrian forecasts, the mean of 3 seeds (single seeds 14.12, 14.14, 14.06). `python -m spotforecast.evaluate --ensemble --config lstm_v2 --lgbm lgbm_v2` adds LightGBM alone, + Ridge, + the LSTM seeds and + both. A test checks its information set like that of the LSTM.

| Validation year, €/MWh (Colab) | MAE | RMSE |
|---|---|---|
| Ridge | 16.6 | 30.8 |
| LSTM, mean of the 5 base runs | 15.8 | 30.4 |
| LSTM + Ridge | 14.6 | 29.0 |
| **LightGBM, mean of 3 seeds** | **13.9** | 29.2 |
| LightGBM + Ridge | 14.1 | 28.5 |
| LightGBM + LSTM | 13.6 | 28.8 |
| LightGBM + LSTM + Ridge | 13.6 | 28.3 |

  - [x] **Decision: LightGBM alone is model v2.** The ensembles are 0.3 €/MWh better, less than the 0.5 of the decision rule. LightGBM alone also needs no GPU and refits in a few minutes on a laptop CPU, which keeps the later live forecast and the regular retraining simple.
  - [x] `python -m spotforecast.final_v2` refits LightGBM on train + validation (a fixed number of trees, so nothing else changes), evaluates it once on the test period and writes `reports/test_results_v2.md`, the models go to `models/final_v2/`; with the report present it only shows it. The dry run (`--dry-run`, train → validation, nothing saved) gives 13.9 as above; Diebold-Mariano against Ridge −6.6 (p < 0.0001); per quarter 12.4, 12.6, 17.5 (the Dunkelflaute) and 13.2.
  - [x] **Tuning LightGBM** before the test (decision of the user), locally: `python -m spotforecast.tune_lgbm --trials 60` (25 minutes; log `logs/tune_lgbm_v2.log`, trials `logs/optuna_lgbm_v2.log`). Every trial fits on the training split and is validated on the whole validation year like the dry run, one seed per trial (the seeds differ by only about 0.05). Searched: number of trees, learning rate, leaves, minimum leaf size, row and column subsampling, L2 regularization and the loss (squared error, Huber, L1). Trial 0 is the current config. Afterwards the 5 best trials were confirmed with all 3 seeds (`--confirm`).

| Validation year, MAE in €/MWh | seed 1 | seed 2 | seed 3 | mean forecast | RMSE |
|---|---|---|---|---|---|
| settings of the feature selection | 14.15 | 14.15 | 14.03 | 13.93 | 29.1 |
| **trial 48** | 13.52 | 13.58 | 13.46 | **13.43** | 28.1 |
| trial 55 | 13.58 | 13.55 | 13.49 | 13.47 | 28.2 |
| trials 45, 42, 51 | | | | 13.50 to 13.53 | |

  - The top is flat: the 10 best trials lie between 13.52 and 13.61 with one seed, all with about 700 to 1500 slower trees (learning rate 0.013 to 0.022), many leaves (77 to 128), small leaves (5 to 9 samples), row subsampling of about 0.65 and some L2 regularization. The squared error wins; Huber and L1 do not help the MAE. Importance: column and row subsampling 0.20 each, number of trees 0.16, learning rate 0.13.
  - **Trial 48 passes the decision rule** (every seed at least 0.5 better, the mean forecast exactly 0.50) and is in `[params]` of `configs/lgbm_v2.toml`, unrounded: rounded to 3 digits the subsamples change and the MAE is about 13.5, so part of the gain is the luck of the best of 60 trials; on the test period about 0.4 can be expected. The dry run reproduces 13.4 (RMSE 28.0; per quarter 11.8, 11.8, 17.0, 13.2; Diebold-Mariano against Ridge −7.5). The 3 seeds now take about 2 minutes to fit instead of 30 seconds.
  - [x] **The single test evaluation** (2026-10-29, locally, `python -m spotforecast.final_v2`, report `reports/test_results_v2.md`, models `models/final_v2/`): 1 April 2025 to 28 October 2026, 573 days, trained on 2352 days until March 2025. The test period is used up.

| Test period, €/MWh | MAE | RMSE | median AE |
|---|---|---|---|
| day D-1 | 29.0 | 45.4 | 16.4 |
| **Ridge** (same features) | **16.6** | **26.5** | 11.5 |
| **LightGBM, final model v2** | **16.9** | 27.3 | **10.5** |

| MAE per quarter | 2025 Q2 | Q3 | Q4 | 2026 Q1 | Q2 | Q3 | Q4 (27 days) |
|---|---|---|---|---|---|---|---|
| LightGBM | 12.8 | 11.1 | 11.2 | 11.0 | 19.3 | 28.7 | 39.9 |
| Ridge | 15.2 | 15.1 | 13.9 | 13.1 | 21.5 | 19.9 | 20.2 |

  - **LightGBM is not better than Ridge over the whole test period** (Diebold-Mariano 0.56, p = 0.71). For 12 months, until April 2026, it is clearly better (11 to 13 against 13 to 15, as on the validation year); from May 2026 it breaks down.
  - **Diagnosis** (after the evaluation, the model stays as it is): no data error (no gaps, no frozen values). From May 2026 the price rises from 79 to 163 €/MWh (October), while the forecast residual load stays low (21 to 26 GW): the price is high at a low residual load, most likely because of higher fuel prices (gas, CO₂), which v2 does not have. LightGBM learned the relation between the residual load and the price of 2018 to 2025 and cannot extrapolate it: its bias grows from −10 €/MWh (May, June) to −28 (August) and −36 (October). Ridge, linear in the prices of D-1, carries the new level forward and stays almost unbiased (−2 to +6). The model was also not retrained for 18 months.
  - Consequences: fuel prices and a regular retraining are needed (they were already on the list for later); trees need a model of the price level (e.g. the target relative to the price of D-1) or a linear part.
- [ ] ~~**V7. Report**~~: replaced by phase 3 (decision of the user on 2026-10-30): v2 is not fundamentally better, so the work starts again with more data. The documentation is a description of the method, not a comparison of models.
- [ ] Research: when do the transmission system operators publish their day-ahead forecasts, before or after 12:00 on D-1? If after, the report has to say so. (Partly answered in phase 3, see "Publication times" in its steps.)
- Later: a live forecast for tomorrow (for the portfolio web view; needs `predict` without an actual price and the forecasts of tomorrow) and a regular retraining, because the market changes; power plant outages and the neighbours' load from ENTSO-E; a probability of price spikes.

## Phase 3: a new start with fuel prices and weather (planned)

Decided by the user on 2026-10-30, after the test of v2:

- **Start again** instead of polishing v2, with **fuel prices** (gas, CO₂, possibly coal) and **weather data**; the user downloads what cannot be fetched automatically. A **quarter-hourly resolution** (the auction sets quarter-hourly prices since 1 October 2025) is an option to be weighed.
- **Documentation: the method, not a comparison.** The repository describes what was done and why, also mathematically (task and information set, scaling, models, losses, evaluation and test), and why one approach worked better than another, e.g. why trees cannot carry a new price level forward and a linear model can.

Lessons of phase 2 that the new start builds on:

- The price level changes (2026: +60 % at the same residual load). A model must either see its drivers (fuel prices) or carry the level of the last days forward (a target relative to the price of D-1, as the residual anchor of the LSTM, or a linear part), and it has to be retrained regularly.
### Decisions

- **Hourly resolution** for now: quarter-hourly prices exist only since October 2025, too little to train on; the hourly price is the mean of the quarter hours. A model of the profile within the hour can follow later.
- **Data**: fuel prices first (gas TTF and CO₂ from the EEX auctions, fetched by a script, kept out of the repository because their terms do not clearly allow it); weather from Open-Meteo (CC BY 4.0) in a second step, with the choice between real forecasts of D-1 (only from 2024), archived short-term forecasts (from 2021/2022) and reanalysis (ERA5, only shifted); the neighbours' forecasts and power plant outages from ENTSO-E later (needs a token of the user).
- **Splits as in v2** (decision of the user): training October 2018 to March 2024, validation April 2024 to March 2025, test from April 2025. A new model has not seen the test period, but we have: we know the price rise of 2026 and that v2 failed on it, and the plan of phase 3 follows from that. A test number of phase 3 is therefore slightly optimistic. Rules against it:
  1. Every decision is taken on the training and validation data with the decision rule, never on the test period; the test is evaluated once at the end, as before.
  2. The report says that the test period was already used for the evaluation of model v2. The fuel prices are not a consequence of that test: they were part of model v1, and phase 2 planned them from the start (its decision "v2 starts without them, they are added once a free source is found"); the report presents them as that plan.
  3. Optional, as a clean confirmation: the live forecasts of the portfolio view from a fixed date on are a test that nobody has seen.

### Steps of phase 3

- [x] **P1. Fuel prices.** `python -m spotforecast.data.fuel` downloads the TTF gas price (Yahoo Finance, from January 2018) and the EUA auction prices (EEX, from 2012) and writes them hourly to `data/raw/fuel.parquet` (not in the repository, see `data/README.md`). Every hour holds the price of an earlier day; models use them shifted by 12 hours (`gas price_lag12`, `CO2 price_lag12`), a test checks this for every v2/v3 config and the shift itself. No gaps from October 2018 to today. On 2 November 2026 Yahoo returned only the last day of the TTF history (also with `range=max`), probably after the change of the front month; since then every download is kept in `data/raw/fuel/` and combined with the earlier ones, and the module stops instead of writing a column with missing hours. The quarterly means confirm the diagnosis of v2: the gas price doubled in 2026 (30 to 46 EUR/MWh in 2025, 85 in October 2026).
- [x] **P2. Pipeline.** `configs/data_v3.toml` extends `configs/data_smard.toml` (a config can name a `base` now) and joins `smard.parquet` and `fuel.parquet` (a data config can list several files). The splits are those of v2 (1989, 363 and 573 days).
- [x] **P3. Weather: left out** (decision of the user on 2026-10-30), and the ENTSO-E data too; both are named in the method documentation as possible extensions. Adding a group later would not mean starting again: the feature selection only tests the new group on top of the current choice (minutes), the LSTM and the combination are checked once more on Colab. Reasons: no free source has realistic weather forecasts of 12:00 on D-1 for the whole training period: Open-Meteo's real forecasts with one day of lead time (Previous Runs API) start in January 2024, after the training split; its archived forecasts (Historical Forecast API, from 2021/2022) are stitched from the first hours of every model run, so they are close to measurements, not forecasts of the day before, and miss 2018 to 2021 (this corrects the plan of 2026-10-30 to use them). Realistic options: the measured weather (ERA5 reanalysis, all years) shifted by 12 hours, which adds little beyond the forecasts of the transmission system operators that already come from weather forecasts; or the day-ahead forecasts of the neighbouring countries and the power plant outages from ENTSO-E (needs a free token of the user).
- [ ] **Publication times** (the research item of phase 2, partly answered): by the EU transparency regulation 543/2013 the day-ahead load forecast is published at the latest two hours before the gate closure of the day-ahead market (Art. 6: by 10:00 on D-1), the day-ahead wind and solar forecast at the latest at 18:00 on D-1 (Art. 14). The load forecast is therefore known at 12:00; the wind and solar forecasts on SMARD may be versions of up to 18:00, slightly better than those known at 12:00. The forecast residual load contains them. The method documentation has to state this limitation; the forecasts as of 12:00 are not freely available.
- [ ] **P4. Models on the validation year**, decided with the rules: feature groups with the rule of the feature selection, model changes with the decision rule; Ridge, LightGBM, the LSTM and their combinations, each with and without the fuel prices.
  - [x] **P4a. Screening** (`python scripts/screen_models.py`, 45 seconds, `logs/screen_models_v3.csv`): Ridge, LightGBM (settings of the feature selection, one seed) and their mean, trained until March 2024, MAE on the validation year in €/MWh:

| Features | Ridge | LightGBM | mean of both |
|---|---|---|---|
| base | 16.56 | 15.16 | 14.80 |
| base + fuel | 16.30 | 14.40 | 14.16 |
| base + neighbours (prices, Austria) | 16.89 | 14.12 | 14.12 |
| **base + neighbours + fuel** | 16.45 | **13.71** | 13.81 |

  - **The fuel prices help**: LightGBM −0.76 with the base, −0.41 with the neighbours, better in all four quarters; Ridge −0.26 and −0.44.
  - **The target relative to day D-1 loses everywhere** on the validation year (LightGBM +1.4 to +1.6, Ridge +0.7 to +0.8). A smoother anchor does not help either (LightGBM with base + neighbours + fuel: level 13.71, same hour of D-1 15.17, mean of the last 7 days 15.51, mean of D-1 16.34): the anchor brings the noise of single days into the target, and in a year without a large level shift the trees use the prices of D-1 better as features. **Decision: the price level stays the target**; with the fuel prices the drivers of a new level are now inputs. (`fit_ridge`, `fit_lgbm` keep the option `relative`.)
  - [x] **P4b. Feature selection** with the fuel group, locally (78 minutes; `python scripts/select_features.py --config lstm_v3 --selection feature_selection_v3`, log `logs/select_features_v3.log`, results `logs/feature_selection_v3.csv`): `configs/feature_selection_v3.toml`, the 7 groups of v2 and `fuel`, all 256 combinations, Ridge and LightGBM in the four quarterly folds of the validation year.

| Mean MAE of the 4 folds, €/MWh | Ridge | LightGBM |
|---|---|---|
| Base only | 16.12 | 14.78 |
| Forward selection, 1st group | **fuel** → 15.86 | **fuel** → 14.24 |
| Forward selection, 2nd group | forecast_details → **15.67** | austria → **13.72** |
| Best of the 256 combinations | 15.52 | 13.26 (calendar, forecast_details, neighbour_prices, austria, fuel) |

| Group, average effect when added | Ridge | LightGBM |
|---|---|---|
| **fuel** | **−0.23, better in 93 % of the folds** | **−0.34, 77 %** |
| neighbour_prices | −0.14, 72 % | −0.37, 89 % |
| austria | +0.32, 31 % | −0.26, 74 % |
| forecast_details | −0.17, 72 % | −0.08, 53 % |
| calendar, measured_lag12, conventional_lag12, net_export_lag12 | −0.01 to −0.06 | −0.01 to +0.03 |

  - **The fuel prices are the first choice of both models.** With them the neighbours' prices are no longer selected for LightGBM: on top of fuel and Austria they lower the mean by 0.13 but are better in only 2 of 4 folds. Both groups carry the price level of the coupled market, which is set by the same fuel costs, so they partly replace each other. Without fuel, the neighbours' prices were the strongest group (V4).
  - The best combination of 256 is better than the forward selection, but picking the best of many noisy candidates flatters it; the forward selection with its rule is the decision, as in V4.
  - [x] **P4c. LSTM** on Colab, `configs/lstm_v3.toml` (the LSTM of v2 on the v3 data), 3 seeds each, MAE on the validation year:

| LSTM features | MAE, €/MWh | RMSE | best epoch |
|---|---|---|---|
| base (v2, the same data without fuel; V5) | 15.83 ± 0.21 | 30.56 | |
| **base + fuel** | **15.13 ± 0.10** | 31.07 | 19 |
| base + fuel + forecast_details | 15.38 ± 0.21 | 31.31 | 17 |
| base + fuel + austria | 19.17 ± 0.78 | 34.43 | 19 |

  - **Fuel passes the decision rule for the LSTM** (0.70 better, the spread of the seeds is 0.1 to 0.2) and is in `configs/lstm_v3.toml`. More groups make it worse; with the Austrian forecasts it fails as it did with the neighbours' prices in V5.
  - LightGBM with the forward selection of P4b, `configs/lgbm_v3.toml` (base + austria + fuel, the settings of the feature selection), on the same validation year: seeds 13.94, 14.16, 13.94, their mean forecast **13.9** (RMSE 29.3); Ridge with the features of the LSTM 16.3. LightGBM stays ahead of the LSTM by 1.2. On this split it is as good as LightGBM of v2 before its tuning (13.9 as well): the gas price hardly moved in the validation year (31 to 47 €/MWh), so the fuel prices can show only a part of their value there.
  - [ ] **P4d. Tuning and combinations.** First the tuning of LightGBM v3, so that the combination is decided with the final LightGBM, then on Colab its combinations with the LSTM seeds and Ridge.
    - [x] **Tuning** of LightGBM v3 as in V6, locally (`python -m spotforecast.tune_lgbm --config lgbm_v3 --study lgbm_v3 --trials 60`, about 25 minutes, log `logs/tune_lgbm_v3.log`): the top is flat, the 5 best trials give 13.61 to 13.69 with 3 seeds against 13.86 with the settings of the feature selection; **no trial is 0.5 better with every seed, so `configs/lgbm_v3.toml` keeps them** (unlike v2, where the tuning gained 0.5). The best trials regularize more (leaves of 68 to 135 samples, L2 of 9 to 22, 280 to 500 trees), v2 went the other way; importance: leaves 0.29, column subsampling 0.19, L2 0.18.
    - [x] **Combinations** on Colab: LightGBM v3 alone, with Ridge, with the 3 LSTM seeds of `configs/lstm_v3.toml` and with both, fixed equal weights (`python -m spotforecast.evaluate --ensemble --config lstm_v3 --lgbm lgbm_v3`). Decision rule: at least 0.5 better than LightGBM alone.

| Validation year, €/MWh | MAE | RMSE |
|---|---|---|
| Ridge | 16.3 | 30.4 |
| LSTM v3, mean of 3 seeds | 14.9 | 30.9 |
| LSTM + Ridge | 14.1 | 29.0 |
| LightGBM v3, mean of 3 seeds | 13.9 | 29.3 |
| LightGBM + Ridge | 14.0 | 28.5 |
| **LightGBM + LSTM** | **13.1** | 29.2 |
| LightGBM + LSTM + Ridge | 13.2 | 28.4 |

  - **Decision: model v3 is the mean of LightGBM v3 (3 seeds) and the LSTM v3 (3 seeds), 50/50.** It is 0.8 better than LightGBM alone, in all four blocks of hours (00–06: 7.7 against 8.8). Ridge adds nothing (13.2). In v2 the same combination gained only 0.3: with the fuel prices the LSTM improved more (15.8 → 14.9) than LightGBM (13.9 → 13.9), and the two make more different errors.
  - Phase 3 has no single model any more that is clearly better alone; the next steps keep the two models together.
- [ ] **P5. Retraining** in the evaluation: a walk-forward over the validation year, as in the later live operation. `python -m spotforecast.walk_forward` cuts a split into periods (`--interval none`, `quarter` or `month`); for each period LightGBM, the LSTM and Ridge are fitted on all days before it, with the scaling of these days, and forecast its days. The LSTM trains a fixed number of epochs (the median best epoch of its validation runs, as in `final.py`), live operation has no validation split for early stopping. The forecasts are saved per period, model and seed in `logs/walk_forward/` (in EUR/MWh, every period has its own scaling), so an interrupted run continues and LightGBM and the LSTM can run on different machines; the result is one row per hour in `logs/walk_forward/<split>_<interval>.csv`, also the data for the figures of the method documentation. `--split test` needs `--final`.
  - Check of the module: fitted once (`--interval none`) LightGBM gives 13.86 and Ridge 16.30 on the validation year, exactly the numbers of `evaluate` and of the tuning.
  - [x] Locally: LightGBM and Ridge refitted every quarter and every month (3.5 minutes, log `logs/walk_forward_val.log`), MAE on the validation year in €/MWh:

| Refitted | LightGBM (3 seeds) | Ridge |
|---|---|---|
| never (once, before the year) | 13.86 | 16.30 |
| every quarter | 13.63 | 15.87 |
| every month | **13.39** | **15.69** |

    Monthly refits help both models (LightGBM −0.47, Ridge −0.61), most in the second and third quarter of 2024 (LightGBM 12.1 → 11.4 in Q2); in the first quarter of 2025 LightGBM is worse with monthly refits (13.2 → 14.0), its models of January to March have the Dunkelflaute of November and December 2024 in their training data. LightGBM alone stays just under the 0.5 of the decision rule; the decision is taken for model v3 with the LSTM.
  - [x] On Colab: all three models fitted once and refitted every month (the LSTM 19 epochs, the median best epoch of its three validation runs), MAE on the validation year in €/MWh:

| Refitted | LightGBM | LSTM | Ridge | **model v3** |
|---|---|---|---|---|
| never (once, before the year) | 13.86 | 15.76 | 16.30 | 13.50 |
| every month | 13.39 | 14.42 | 15.69 | **12.74** |

  - **Decision: the final evaluation refits every month.** Model v3 gains 0.76 (decision rule 0.5), the LSTM most (−1.34). In the first quarter of 2025 LightGBM is worse with refits (14.0 against 13.2), the LSTM better (13.5 against 14.7), together still better (12.3 against 12.6).
  - **The LSTM with a fixed number of epochs is 0.9 worse than in P4d** (15.76 against 14.9): there, early stopping chose the best epoch on the validation year itself, which flatters the number; besides, the learning rate schedule follows the training loss without a validation split. The honest number of the LSTM is the one without early stopping on the evaluated data. Model v3 without refits is therefore only 0.36 better than LightGBM alone, less than the rule; with monthly refits, the procedure of the final evaluation, it is 0.65 better (12.74 against 13.39), so the combination of P4d holds.
- [ ] **P6. Final evaluation** on the test period, once, with the procedure of P5: `python -m spotforecast.final_v3` runs the walk-forward of model v3 with monthly refits on the test period (19 months, 57 LSTM runs, on Colab) and writes `reports/test_results_v3.md` (errors of day D-1, Ridge, LightGBM, LSTM and model v3, per block of hours and per quarter, the bias per quarter, Diebold-Mariano tests; it states that the test period was used before for v2 and the limitation of the publication times). With the report present it only shows it. `walk_forward` now also keeps the prices of day D-1 as the naive reference.
  - [x] **Dry run** on Colab (`--dry-run`, the validation year from the saved forecasts of P5): model v3 12.7 (RMSE 27.8, bias −1.6), LightGBM 13.4, LSTM 14.4, Ridge 15.7, day D-1 31.1, exactly the numbers of P5; Diebold-Mariano of model v3 against LightGBM −3.39 (p = 0.0003), against Ridge −7.40. The Dunkelflaute quarter (Q4 2024) is the weak spot: MAE 15.8, bias −8.5, all models forecast too low. The note "changes that were not committed" in the report came from Colab's links of `models/` and `logs/` to Drive; the commit note now only looks at `src/`, `configs/` and `pyproject.toml`.
  - [x] **The single test evaluation** (2026-11-02, Colab with a GPU, about one hour, commit 1906e0c, `reports/test_results_v3.md`): 1 April 2025 to 28 October 2026, 573 days, 19 monthly refits. The test period is used up.

| Test period, €/MWh | MAE | RMSE | median AE | bias |
|---|---|---|---|---|
| day D-1 | 29.0 | 45.4 | 16.4 | −0.3 |
| Ridge | 16.1 | 26.1 | 11.0 | −0.8 |
| LightGBM | 14.7 | 24.4 | 9.6 | −4.2 |
| LSTM | 14.9 | 25.6 | 9.9 | −0.7 |
| **model v3** | **13.5** | **23.3** | **8.9** | −2.4 |

| MAE per quarter | 2025 Q2 | Q3 | Q4 | 2026 Q1 | Q2 | Q3 | Q4 (27 days) |
|---|---|---|---|---|---|---|---|
| model v3 | 12.8 | 12.2 | 10.6 | 10.8 | 16.6 | 16.2 | 18.9 |
| bias of LightGBM | 0.2 | −4.5 | 0.7 | −2.3 | −5.0 | −10.1 | −17.1 |
| bias of the LSTM | 2.9 | −3.3 | −6.1 | 0.2 | 4.0 | −0.6 | −5.0 |

  - **Model v3 is significantly better than each of its parts** (Diebold-Mariano against LightGBM −7.2, LSTM −8.8, Ridge −10.0, all p < 0.0001), and as good on the test period as on the validation year (13.5 against 12.7).
  - **The price rise of 2026 no longer breaks the forecast**: model v3 has an MAE of 16 to 19 in the second half of 2026, when the price rose to 163 €/MWh; the error grows with the price level and its volatility (day D-1: 33 to 48). v2 had 29 and 40 there.
  - **LightGBM still falls behind a rising level** despite the fuel prices and the monthly refits: its bias reaches −10 and −17 in the last two quarters. **The LSTM stays almost unbiased** (−0.6 and −5.0): it forecasts the change against the last known price (the residual anchor of its output layer), so it carries a new level forward, like Ridge, which is linear in the prices of D-1. A tree only outputs means of training targets. This is the reason why the combination works: LightGBM is more accurate in a stable market, the LSTM keeps the level.
  - [ ] **The model for live forecasts** (decision of the user: build it now): `python -m spotforecast.final_v3 --export` trains LightGBM and the LSTM with the seeds 1 to 3 once on all days of the data (2925 days, October 2018 to 28 October 2026), the next monthly refit of live operation, and saves them to `models/final_v3/` (LSTM weights without optimizer state with config and feature dimensions, LightGBM trees, the training end in the JSON files; about 20 MB, in the repository like the models of v1 and v2). Only after the test, it trains on the test period. Checked locally with one seed and one epoch: the LSTM is rebuilt by `load_run`, LightGBM has its 300 trees. Its forecasts of days it was trained on are no evaluation; the honest forecasts of the test period are those of the walk-forward.
- [ ] **P7. Documentation of the method** (with the mathematics), figures, README.
  - [x] The final models are in `models/final_v3/` (exported on Colab, all six load; trained until 28 October 2026).
  - [x] **Results notebook** `notebooks/05_results_v3.ipynb`, figures in `reports/figures/v3_*.png`. It uses only the honest walk-forward forecasts, copied to `reports/forecasts_v3_test.csv` (one row per hour: the actual price and the forecasts of model v3, LightGBM, the LSTM, Ridge and day D-1; SMARD prices and our forecasts, no fuel data), so it runs from the repository; the final model only for what LightGBM relies on. Sections and findings:
    1. Overview: MAE per month with the price; the error grows with the level and the volatility of 2026.
    2. The price level: the bias of LightGBM reaches −11 to −17 €/MWh from August to October 2026, the LSTM stays within −5 to +3; why the combination works.
    3. **The difficult days** (the MAE of day D-1 per day, i.e. how much the price changed from the day before): on the hardest 10 % (58 days, naive 72.5) model v3 has 22.5, on the other days 12.5. On 87 of 573 days it is worse than repeating the day before: 74 of them are calm days, 10 have extreme prices.
    4. **Hard days forecast well** (the three hardest with the largest avoided share of the naive error, and the spike above 500 forecast best): 14 March 2026 (5.3 against 72.6), 8 June 2026, 27 November 2025, 22 September 2026 (spike of 596, peak timing right, half its height). On all four the forecast residual load changed by 18 to 25 GW from the day before.
    5. **The largest errors**: −414 €/MWh at midday on Sunday 26 April 2026 (forecast about −30), the evening peak of 666 on 24 June 2026 and the over-forecast of the following day, the scarcity day 25 November 2025 (above 270 all day at a residual load of 57 GW).
    6. **Extremes are pulled towards the middle**: between 25 and 200 €/MWh the mean forecast is within 7 of the price; below −100 a mean of −193 against −46, above 400 484 against 250 (the conditional mean of a model trained on the squared error).
    7. Error per hour: night 7 to 9, largest in the evening peak (19:00, 20:00) and at midday.
    8. What LightGBM relies on (gain of the final model): the price of the same hour on D-1 and D-7 56 %, the prices of the last 7 days 28 %, the forecast residual load 11 %, gas and CO₂ together 4 %.
  - [x] **Comparison notebook** `notebooks/06_compare_v2_v3.ipynb` (request of the user): model v2 and model v3 on the same 573 test days with the figures of `03_results.ipynb` (overview table, the whole period and two weeks around the highest price, day by day, hour of the day, weekday and price level, error distribution, daily MAE of v3 against v2, six single days). The forecasts of v2 are recomputed from `models/final_v2/` (MAE 16.89, as in its test report), those of v3 come from `reports/forecasts_v3_test.csv`. Adapted to the 19 months: daily means instead of every hour, the daily MAE as a 7-day rolling mean.
    - **Until April 2026 both are equally accurate** (v2 11.8, v3 11.9; v3 better on 43 % of the days). **The whole difference comes from May to October 2026** (v2 28.0, v3 17.0; v3 better on 88 % of the days), when the price level rose: model v3 is not more accurate in a stable market but robust to a moving level. Bias overall v2 −7.5, v3 −2.4; above 200 €/MWh both about −34. The hourly errors correlate with 0.84.
  - `docs/method.md`: the task and the information set, the data and its timing, the evaluation (splits, decision rules, walk-forward, Diebold-Mariano, the reuse of the test period), the models with their mathematics, what worked and why, the limits and possible extensions (no comparison tables of the model versions).
  - The README as a short entry with a link to the method.

### Where the error of model v3 comes from, and what could lower it (2026-11-02)

The user finds an MAE of 11 to 13 €/MWh too high. Analysis of the test forecasts (`reports/forecasts_v3_test.csv`, no new evaluation):

- **Extremes**: the 12 % of the hours with prices below 0 or above 200 €/MWh cause 25 % of the error (MAE 28.6); the other 88 % have an MAE of 11.5. The 5 % largest hourly errors (above 38) are 25 % of the error; without them the MAE would be 10.6.
- **Level and shape**: the daily mean of the forecast is off by 9.1 on average, the shape within the day by 11.5; getting the level of a day right is a large part.
- Negative prices: model v3 forecasts a negative price in 65 % of the 1011 negative hours, with 143 false alarms.
- **Benchmark**: against the seasonal naive forecast of the open EPF benchmark of Lago, Marcjasz, De Schutter and Weron (2021, Applied Energy; D-7 on Monday, Saturday and Sunday, D-1 otherwise) model v3 has an rMAE of 0.446 (LightGBM 0.486, LSTM 0.493, Ridge 0.531). The best methods of that benchmark reach 0.374 (DNN ensemble) and 0.395 (LEAR ensemble) on the German market of 2016 and 2017 (corrected values of the erratum), with similar inputs (load, wind and solar forecasts), daily recalibration and no fuel prices. On our test period that would be an MAE of about 11 to 12; below that needs information the models do not have.

Ideas, not decided yet:

- Methods without new data (from the EPF literature): daily instead of monthly recalibration; a variance-stabilizing transformation of the prices (asinh, Uniejewski, Weron and Ziel 2018) instead of the trimmed z-scaling, which reduces the weight of spikes and handles negative prices; averaging models of several calibration windows (the last 1, 2, 4 years and all), which adapts faster to a new level; LEAR (LASSO, one model per hour) instead of Ridge as the linear member.
- Data for the extremes and the level: power plant outages and the load, wind and solar forecasts of the neighbouring countries (ENTSO-E), the day-ahead gas price of the German hub THE instead of the TTF front month.
- What the models learn from (interest of the user): SHAP values of LightGBM (TreeSHAP), partial dependence of the forecast on the forecast residual load at different gas prices (the learned merit order), permutation importance on the validation year for LightGBM and the LSTM, and for the LSTM the hours of its history window that matter.
- A new model would have to be decided on the validation year again; its test is either the seen test period (with the note of phase 3) or forecasts made live from a fixed date on.

**Literature** (2026-11-02, request of the user: approaches that fit, always justified): [`docs/literature.md`](docs/literature.md), with sources. The point of the user: spikes are the most important prices to hit, so methods that lower their weight in training (e.g. the asinh transformation) must not be judged by the MAE alone. A point forecast trained on the squared or absolute error estimates the conditional mean or median and can only hit a spike when the inputs make it nearly certain; the risk of a spike is better forecast directly. Ordered plan of the page:

1. Explain the models (notebook 07, below).
2. Forecast the risk of extreme prices: a probability model for spikes and negative prices next to the point forecast (Hagfors et al. 2016, German day-ahead market), or a distributional output of the LSTM, e.g. Johnson's SU (Marcjasz et al. 2023, German market, better than LEAR and DNN with quantile regression averaging).
3. Adapt to a moving level: average over calibration windows (Hubicka, Marcjasz and Weron 2019) and combine LightGBM and the LSTM with adaptive weights (Bernstein Online Aggregation, arXiv 2601.02856).
4. Variance stabilizing transformation (Uniejewski 2025: up to 14.6 % lower errors for LEAR, most in volatile regimes), only with the error on the spike hours as a second criterion.
5. Information about scarcity (ENTSO-E outages and neighbours, the day-ahead gas price of THE), and with it a data-driven merit order (Ghelasi and Ziel 2026, better than machine learning on the German market).
6. NBEATSx instead of the LSTM (state of the art on the EPF benchmark), LEAR instead of Ridge.

- [x] **Explanation notebook** `notebooks/07_explain_v3.ipynb` (run on 2026-11-03, about 7 minutes on the laptop CPU, figures `reports/figures/v3_explain_*.png`). Findings:
  - **What moves the LightGBM forecasts** (mean absolute SHAP value): the forecast residual load of the hour 30 €/MWh, the prices of the last 7 days 16, the price of the same hour on D-1 12, CO₂ 8, gas 2. The gain of notebook 05 ranks the price of D-1 first: it is used for many small corrections, the residual load decides the large moves.
  - **The level comes from the price history, not from the gas price**: in 2026 the forecast followed the rising price through the prices of the last days (+26 to +48 €/MWh from June to October), while the contribution of the gas price only grew from 0 to +5 although the gas price doubled; following the last days means following with a delay, the bias of 2026. The CO₂ price adds a constant +6 to +10 (above its training mean the whole time; possibly a marker of the period).
  - **The learned merit order**: in the data, gas above 80 €/MWh instead of below 40 means about +105 €/MWh at 30 GW of residual load (partly other scarcities of 2022); physically about +140 €/MWh for 70 €/MWh more gas in a plant with 50 % efficiency. LightGBM learned a steep relation with the residual load (47 to 260 €/MWh from 10 to 65 GW) but only +9 (30 GW) to +23 (40 GW) for gas from 30 to 100 €/MWh; the LSTM a flat one (85 to 150) with almost no gas effect. Both learn the level from the price history, because the slow gas price moves together with it in the training data.
  - **The LSTM is "the last price plus a change"**: 95 % of the attribution of its price history falls on the last hour (the residual anchor), the forecast residual load of day D is its second input; gas, CO₂ and the earlier hours of its 8-day window hardly matter. It keeps a new level but dampens extremes.
  - **Spike hours** (194 hours above 250 €/MWh, mean 311): LightGBM forecast 248, model v3 236; LightGBM sees them through the residual load (+47) and the prices of the last days (+47, +42; spikes come in episodes). In these hours the combination with the LSTM costs accuracy.
  - **Hard days from the inside**: the scarcity day 25 November 2025 has 55 of 127 €/MWh above the base value that the residual load does not explain; on the Sunday with −414 €/MWh nothing in the inputs shows the depth of the surplus.
  - Consequences for the plan of `docs/literature.md`: the delay of the level argues for a relation that carries the fuel costs by construction (data-driven merit order) or for faster adaptation (calibration windows, adaptive weights); the spike hours argue for a separate spike model or weights that depend on the situation; the unexplained scarcity for outage data.
  - Method: SHAP values of LightGBM on the honest test forecasts (refitted for every test month, seed 1, which reproduces the MAE of that seed in the test run; MAE 14.81 against 14.73 of the mean of three seeds), the monthly mean contribution per group, the learned merit order of LightGBM and the LSTM (partial dependence on the residual load at gas prices of 30, 60, 100 €/MWh) against the data, the hard days and the spike hours from the inside, and integrated gradients of the LSTM over its history window (final model). The data alone: at 30 GW of forecast residual load the median daily price is about 60 €/MWh with gas below 40, 105 with gas 40 to 80 and 165 with gas above 80 (`reports/figures/v3_explain_merit_order_data.png`).

## Colab runs of phase 3

The model for live forecasts, after the test (about 10 minutes with a GPU). Commit `reports/test_results_v3.md` first and push, the export only runs when the report is there. The Colab clone still has the report of the test run as an untracked file, which stops `git pull`; the same file is in the repository, so the cell removes it first. The last line copies the models and the forecasts of the walk-forward to Drive; from there `final_v3/` goes to `models/final_v3/` (commit it), the two CSV files to `logs/walk_forward/`:

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
%cd /content/spotforecast
!rm -f reports/test_results_v3.md
!git pull
!pip install -q -e .
!cp /content/drive/MyDrive/spotforecast/fuel.parquet data/raw/fuel.parquet
!python -m spotforecast.final_v3 --export
!cp -r models/final_v3 logs/walk_forward/test_month.csv logs/walk_forward/val_month.csv /content/drive/MyDrive/spotforecast/
```

P6 (done), first the dry run on the validation year. It uses the saved forecasts of P5 (`logs/walk_forward/val_month/` on Drive) and only adds the prices of day D-1, so a CPU runtime is enough (about 2 minutes). Push the code first:

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
!cp /content/drive/MyDrive/spotforecast/fuel.parquet data/raw/fuel.parquet
!python -m spotforecast.final_v3 --dry-run
```

Then, after the dry run was checked, the single evaluation on the test period with a GPU runtime (57 LSTM runs, about 2 to 3 hours; if Colab disconnects, run the cell again, it continues with the missing months). The report is written into the Colab clone, which is not on Drive, so the last line copies it to Drive; from there it goes into the repository:

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
%cd /content/spotforecast
!git pull
!pip install -q -e .
!cp /content/drive/MyDrive/spotforecast/fuel.parquet data/raw/fuel.parquet
!python -m spotforecast.final_v3
!cp reports/test_results_v3.md /content/drive/MyDrive/spotforecast/
```

P5 (done), the walk-forward over the validation year with all three models, fitted once and refitted every month (39 LSTM runs of the fixed number of epochs, about 1 to 2 hours on the GPU; LightGBM on the 2 CPU cores of Colab adds about 15 minutes). If Colab disconnects, run the cell again, it continues with the periods that are missing.

It needs a GPU runtime (Runtime → Change runtime type → T4 GPU); when the usage limit of Colab is reached, Colab only offers a CPU runtime, and the first line of the cell stops. The fuel prices are not downloaded on Colab but copied from Drive: on 2 November 2026 Yahoo returned only the last day of the TTF history, and the same file locally and on Colab keeps LightGBM and the LSTM on the same data. Upload `data/raw/fuel.parquet` once to `MyDrive/spotforecast/` and push the code first:

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
%cd /content/spotforecast
!git pull
!pip install -q -e .
!cp /content/drive/MyDrive/spotforecast/fuel.parquet data/raw/fuel.parquet
for interval in ["none", "month"]:
    !python -m spotforecast.walk_forward --models lgbm lstm ridge --interval {interval}
```

Send back the two tables at the end of the output.

P4d (done), the combinations of LightGBM v3 with the LSTM seeds of `configs/lstm_v3.toml` and Ridge on the validation year (about 2 minutes; the LSTM models are on Drive, LightGBM is fitted in the cell). Push the code first; `fuel.parquet` is still in the Colab session if it was not restarted, otherwise the download line fetches it again:

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
!python -m spotforecast.data.fuel
!python -m spotforecast.evaluate --ensemble --config lstm_v3 --lgbm lgbm_v3
```

P4c (done), the three LSTM candidates of phase 3 with 3 seeds each (9 runs, about 20 to 45 minutes on the GPU). Push the code first. The fuel prices are not in the repository, so the cell downloads them first (`data/raw/fuel.parquet`, about a minute; it needs `data/raw/smard.parquet`, which comes with `git pull`):

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
!python -m spotforecast.data.fuel
v3 = "--config lstm_v3 --selection feature_selection_v3"
for groups in ["--groups fuel", "--groups fuel austria", "--groups fuel forecast_details"]:
    for s in [1, 2, 3]:
        !python -m spotforecast.train {v3} --seed {s} {groups}
```

Then, in a new cell, the comparison to send back:

```python
!python scripts/compare_runs.py --config lstm_v3 --selection feature_selection_v3
```

## Colab runs of phase 2

V6, LightGBM together with the LSTM seeds of the base on the validation year (done; about 1 to 2 minutes, the LSTM models are on Drive, LightGBM is fitted in the cell). Push the code first:

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
!python -m spotforecast.evaluate --ensemble --config lstm_v2 --lgbm lgbm_v2
```

V5, the three LSTM candidates of model v2 with 3 seeds each (9 runs, about 20 to 45 minutes on the GPU). The data comes with `git pull`, because `data/raw/smard.parquet` is in the repository:

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
v2 = "--config lstm_v2 --selection feature_selection_v2"
for groups in ["", "--groups neighbour_prices austria", "--groups calendar forecast_details measured_lag12"]:
    for s in [1, 2, 3]:
        !python -m spotforecast.train {v2} --seed {s} {groups}
```

Then, in a new cell, the comparison to send back:

```python
!python scripts/compare_runs.py --config lstm_v2 --selection feature_selection_v2
```

V4, the feature selection, ran locally instead (Colab's 2 CPU cores are slower than a laptop):
`python scripts/select_features.py --config lstm_v2 --selection feature_selection_v2`.

`/content/spotforecast` is the folder of the clone on Colab (a new clone without a folder name would be called `day-ahead-price-forecast`).

## Colab runs of phase 1

Push the code first; models/ and logs/ stay on Drive as before. A training run takes about one minute on the Colab GPU. In a Colab cell, `!` commands take Python variables in `{}`; no comments after `%cd`.

Step 6, the search (about 20 to 30 minutes: with early stopping a trial takes 15 to 35 seconds on the Colab GPU). If Colab disconnects, run the same cell again, the search continues where it stopped. `--trials 100` would extend the same search to 100 trials:

```python
%cd /content/spotforecast
!git pull
!pip install -q -e .
!python -m spotforecast.tune --trials 50
```

Then, in a new cell, the best trials and the options of the 5 best:

```python
!git pull
!python -m spotforecast.tune --summary
```

Copy the printed `candidates = [...]` list into a cell and train every finalist with 3 seeds (15 runs, about 10 minutes):

```python
candidates = [...]   # replace [...] by the list from the summary
for best in candidates:
    for s in [1, 2, 3]:
        !python -m spotforecast.train --seed {s} {best}
!python scripts/compare_runs.py
```

Step 6, the ensemble of the trained runs (a few minutes, nothing is trained):

```python
%cd /content/spotforecast
!git pull
!python -m spotforecast.evaluate --ensemble
```

Step 7, first the dry run on train → validation (about 2 minutes, nothing is saved, the test split is not touched):

```python
%cd /content/spotforecast
!git pull
!python -m spotforecast.final --dry-run
```

Then, only if the dry run is fine and only once, the evaluation on the test split. The report is printed and written to `reports/test_results.md` of the Colab copy; copy it to Drive, then commit it to the repository:

```python
!python -m spotforecast.final
!cp reports/test_results.md /content/drive/MyDrive/spotforecast/
```

## Expected accuracy

Validation MAE in €/MWh, with the inputs of day D as perfect forecasts:

| | MAE | vs day D-1 (37.9) |
|---|---|---|
| Measured: Ridge, base features | 24.4 | −36 % |
| Measured: Ridge, selected features | 20.4 | −46 % |
| Measured: LSTM, current config | 18.7 | −51 % |
| Measured: 18 LSTM runs + Ridge (step 6) | 17.5 | −54 % |
| Measured: final model, 3 seeds + Ridge (step 6) | 17.6 | −54 % |

- Tuning brought nothing measurable, the ensemble with Ridge brought 1.2 €/MWh. The estimate of 17–18.5 after step 6 held.
- The scaled validation MSE of the ensemble is 1.45 (RMSE 47.1). It will hardly fall below 1 unless a model foresees the December spikes.
- Test split Q1 2025, measured once: **MAE 13.9** (expected 14 to 15), scaled MSE 0.34 (expected 0.5 to 0.6); 21 % below the validation MAE of 17.6, the calmer quarter as expected.
- With real forecasts instead of measured values, the error would be several €/MWh higher.

---

## Model v4: the plan of phase 4 (agreed on 2026-12-20)

Everything above the line is the finished work of phases 1 to 3. This section is the complete plan for model v4, as agreed on 2026-12-20; it replaces the plan of 2026-11-03. Sources: `docs/literature.md` (sections 5, 6 and 8); findings of phase 3: `notebooks/v3/07_explain_v3.ipynb`.

### Starting point and goal

Model v3 (LightGBM and an LSTM, refitted every month, with gas and CO₂ prices) has an MAE of 13.5 €/MWh on April 2025 to October 2026 and an rMAE of 0.446 against the seasonal naive forecast; the best methods of the open benchmark reach 0.37 to 0.40. Where v3 is weak:

- **the level**: the daily mean of the forecast is off by 9.1 €/MWh on average; LightGBM fell behind the rising price of 2026 (bias down to −17 €/MWh), because it took the level from the price history and learned the gas effect far too weakly;
- **spikes**: in the hours above 250 €/MWh the price was 311 on average, the forecast 236; the 12 % of the hours below 0 or above 200 €/MWh cause 25 % of the error;
- **negative prices**: 65 % of the negative hours were forecast negative, with 143 false alarms;
- **scarcity and surplus** (25 November 2025; −414 €/MWh on 26 April 2026) are not in the inputs.

**Goal**: an error on the level of the benchmark (about 11 to 12 €/MWh where v3 has 13.5), better forecasts in these weak spots, and the risk of extreme prices as probabilities.

### Decisions of the user

- **NBEATSx** becomes the new network. The reason, also for the documentation: it is the best method on the German data of the open benchmark (MAE 3.31 against 3.41 for the DNN and 3.61 for LEAR); a public source for its use by commercial providers was not found.
- **LEAR** is evaluated like every other model.
- **Retraining** every month, week and day is compared, also on the spike hours.
- **The ENTSO-E data are there from the start**, so that no model is chosen without them.
- **Losses other than the squared or absolute error** are allowed; the training code is adapted where a loss gives a better model.
- **New data and training methods are decided before the model selection** (next subsections).
- **The test** uses the live days from 29 October 2026.

### What v4 builds on

Lessons of phase 3:

| Finding of phase 3 | Step of v4 |
|---|---|
| The level came from the price history, the gas effect was learned far too weakly (notebook 07) | marginal costs of gas and lignite plants as inputs (A4, B1); weighting of recent days (B3); LEAR re-estimates its gas coefficient every day (C2) |
| Monthly refits helped model v3 (−0.76 €/MWh); each shorter interval gained about 0.2 for LightGBM | monthly, weekly and daily retraining (B3, C4) |
| The daily mean of the forecast is off by 9.1 €/MWh | Swiss price of day D (A3); removing the long-term component (B2); reconciliation with the daily mean (D2) |
| The LSTM used only its last hour; its anchor kept the level of 2026 | NBEATSx uses its 168-hour backcast; the anchor is tested as a variant (C3) |
| Early stopping on the evaluated year flattered the LSTM by 0.9 €/MWh | early stopping only on the last weeks of each training window |
| LightGBM is best in the spike hours, the LSTM kept the level | combination with weights per quantile level (D1) |
| A point forecast cannot hit an uncertain spike | quantile and distributional outputs (C1, C3), event probabilities (D3) |
| Scarcity and surplus are not in the inputs | ENTSO-E outages, margin, forecasts of the neighbours (A2); corrected load forecast (A4) |
| Tuning found little; the best of many trials flatters | small searches, finalists confirmed with three seeds |

New findings of December 2026 (details and sources in `docs/literature.md`, section 8):

| Finding | Step |
|---|---|
| Judging forecasts only on the hours with extreme prices rewards forecasting extremes all the time ("forecaster's dilemma", Lerch et al. 2017) | rules: the spike error always with the false alarms; Brier score, CRPS |
| The Swiss auction closes at 11:00 and publishes from 11:10, so its price of day D is known at 12:00 on D-1; prices of earlier markets improved forecasts by 22 % in Belgium and 9 % in SE3 (Mascarenhas et al. 2025) | A3, B1 |
| The load forecast of the grid operators has systematic, autocorrelated errors; corrected, it lowered the price error in high-price hours by about 15 % (Möbius and Watermeyer) | A4, B1 |
| Hourly available capacity of 384 German units, 2015 to 2024, real-time and ex post (Zenodo 15204429) | A2: check of our outage reconstruction |
| Recency weights of the training days (forget factor, effective memory of 1 to 4 years; Hirsch, Berrisch and Ziel) and similarity weights (Serafin and Nitka 2025) | B3 |
| Removing an extrapolated long-term seasonal component: RMSE −3 to −15 % for linear and LASSO models on German data (Chęć, Uniejewski and Weron 2025) | B2 |
| Recent networks on German prices are retrained weekly to save compute (NBMLSS, QNBM) | B3, C4 |
| Basis networks in the style of NBEATS with distributional (NBMLSS) and quantile outputs (QNBM) are as good as distributional networks and stay interpretable | C3 |
| Ensembles of different configurations (NBEATSx paper, Lago et al. 2021) and of distributional networks (Lebedev et al. 2025) improve point forecasts | C3 |
| Training on several markets helps networks (Lago et al. 2018: Belgium 15.7 → 12.5 % sMAPE; MetaGrid 2026) | C3, needs the data of A2 |
| Instance normalization (RevIN) has no evidence on prices and failed on electricity data | C3: only the anchor variant |
| CRPS learning: combination weights per quantile level and over time (Berrisch and Ziel 2023, 2024) | D1 |
| Reconciling hourly forecasts with block and daily means: hourly −1.2 to −5.5 %, daily mean −2 to −13.4 % (Lipiecki et al. 2025, German and Spanish data) | D2 |
| Distributional forecasts are badly calibrated for negative prices; outcome-conditional recalibration fixes this (Wessel et al. 2026, German data) | D3 |
| Not taken: EXAA prices, futures and the aggregated bid curves (helpful, but the data cost money); data augmentation (2 to 3 % for much effort); foundation models (not better than simple models on the prices of 2024) | |

### Order: data and training methods before the model selection

A decision only holds under the conditions it was measured under: a model chosen before a new input or a new training method came in would have to be chosen again afterwards. Phase 4 therefore goes from what concerns all models to what concerns one model, and a later stage does not change an earlier decision.

| Stage | Decides | For | Measured with |
|---|---|---|---|
| **A. Data and yardstick** | every input, the information set, the metrics; the model code is written, nothing is chosen | all models | tests and data checks |
| **B. Shared training decisions** | the feature groups, the target transformation, the weighting of the training days, the retraining interval | all models | LightGBM (about 4 seconds per fit); LEAR as a second check where the literature is about linear models |
| **C. The training of each model** | loss and output, architecture, ensemble, the interval within the compute budget of the model | LightGBM, LEAR and NBEATSx, each on its own | the model on the validation year, with A and B fixed |
| **D. Model selection and combination** | the members, the combination weights, the reconciliation of hours and blocks, the calibration of event probabilities | the final model | the forecasts of stage C |
| **E. Freeze and test** | nothing; v4 is evaluated once | | the live days from 29 October 2026 |

What cannot be shared (a loss suits a network differently than trees) belongs to stage C of that model, but still comes before the comparison of the models in D. If a later stage gives a reason to doubt an earlier decision (e.g. NBEATSx would need an input that LightGBM rejected), the user decides whether to go back; then every step after it is repeated.

**Why LightGBM is the test model of stage B**: a question costs minutes instead of GPU hours. Its answers are hypotheses for the other models: the one that depends most on the model, the retraining interval, is measured again for NBEATSx in C4; the others are taken over.

### Rules

- **Information set at 12:00 on D-1**: the prices of D-1, also of the neighbours, which come from the same auction as the German price and are never known for day D; **the exception is Switzerland**: its own auction closes at 11:00 and publishes from 11:10, so its price of day D may be used (verified in A3 for 2018 to 2026, confirmed by the user on 2026-12-21). The day-ahead forecasts (the load forecast is published by 10:00; the wind and solar forecasts may be versions of up to 18:00, a documented limitation); measured values shifted by 12 hours; the gas settlement of D-2 and the last CO₂ auction before D-1; **ENTSO-E outages only as they were known at 12:00 on D-1**, reconstructed from their publication times. Every new data module and model config gets a test of this.
- **Splits as in phases 2 and 3**: training October 2018 to March 2024, validation April 2024 to March 2025; every decision is taken there, in a walk-forward with the retraining of the method; no selection and no early stopping on evaluated days. **The live days from 29 October 2026 are not evaluated before E2, not even for model v3**; the data checks of the downloads only look at coverage and missing values.
- **Decision rules**: a model change at least 0.5 €/MWh better (with every seed for models with seeds); a feature group or a shared training decision of stage B at least 0.1 €/MWh better and in 3 of the 4 quarterly folds, the cheaper variant wins a tie. **Second criterion**: the MAE on the hours above 250 and below 0 €/MWh, always reported with the false alarms (hours forecast above 250 or below 0 that were not). A change that lowers the MAE but raises this error by more than 1 €/MWh, or that lowers it only through more false alarms, is discussed with the user.
- **Reported for every candidate**: MAE, RMSE, rMAE against the seasonal naive forecast, the bias per month, the spike and negative-price error with the false alarms, Diebold-Mariano against the reference; for quantile forecasts the CRPS and the pinball loss of the outer quantiles; for event probabilities the Brier score and a reliability diagram.
- **Infrastructure**: long local runs are announced and get a live log; Colab cells start with a GPU check; data that is not in the repository reaches Colab as a copy via Drive; every walk-forward saves per period and continues after an interruption; new downloads get their own file names (`data/raw/smard.parquet` and `fuel.parquet` stay the frozen data of the development); `ROADMAP.md` is kept in sync.

### Clean-up of the repository (2026-12-22)

Asked by the user: the public repository holds only what is still needed, every runnable step is a script, and anyone
can get the data with one script and their own account.

- **Kept on the main branch**: model v3 (configs `data_v3`, `lgbm_v3`, `lstm_v3`; code in `src/spotforecast/v3/`;
  `scripts/v3_walk_forward.py`, `scripts/v3_final.py`; the exported models in `models/v3/`) and everything of v4.
- **Removed, kept in the tag `phase-3`**: the code of models v1 and v2 (training, evaluation, the Optuna tuning, the
  final evaluations, `predict`), their configs (`data`, `lstm`, `lstm_v2`, `lgbm_v2`, `feature_selection` to
  `feature_selection_v3`), their exported models (`models/final/`, `models/final_v2/`), the scripts of phases 1 to 3
  (`compare_runs`, `export_final_models`, `make_figures`, `screen_models`, the old `select_features`), `data/processed/`
  and functions nothing uses any more.
- **Layout**: `src/spotforecast/` holds library code only: `data/` (downloads, preprocessing, features), `models/`,
  `backtest.py`, `studies/` (the studies of stage B: `selection`, `transforms`, `retraining`) and `v3/`; everything that
  is run is a script in `scripts/`. `configs/lstm_v3.toml` no longer builds on `lstm_v2` and holds `final_epochs = 19`,
  the epochs of every refit of the LSTM of v3 (the median best epoch of its validation runs, step P5). Reports and notebooks have one folder per model version.
- **Data**: `scripts/download_data.py` downloads the files of a data config that are missing (`data_v4` by default) or
  a new snapshot (`--date`). It reads the ENTSO-E account from the environment variables or asks for it, hidden, for
  this run only; nothing is saved (`data/README.md`).
- **Checks**: the code of the tag `phase-3` and the new code give identical forecasts (maximal difference 0.0) on the
  first validation month (April 2024, seed 1) for LightGBM, Ridge, the LSTM (one epoch on the CPU) and the naive
  forecast; the walk-forward of v4 (`lgbm_b1`, April 2024, seed 1) is identical to the cache of B3. The tests pass.
- **Incident**: during the restructuring, `scripts/v3_final.py` was started once without arguments before the test
  report had been moved; it did not find the report and began the test walk-forward of model v3. It computed LightGBM
  with seeds 1 and 2 for April 2025 (the seen test period, no live day) and stopped when its output was closed; these
  forecasts were not evaluated. The two forecast files were deleted; the test report of 2026-11-02 and
  `logs/walk_forward/test_month.csv` are unchanged. Since then the script runs the test only with `--force`, otherwise
  it shows the report or stops with an error.

### Stage A: data and yardstick

- [x] **A1. Freeze the live test.** The live days start on 29 October 2026 and are only used in E2; before E2 the downloads are refreshed once more. Downloaded on 2026-12-20 (not in the repository, `data/raw/*` is ignored; logs `logs/download_*_2026-12-20.log`):
  - `data/raw/smard_2026-12-20.parquet`: October 2018 to 20 December 2026, 11:00 (1241 hours more than the frozen file). Compared with `data/raw/smard.parquet`: identical until 26 October 2026; SMARD has since revised measured values of 27 to 29 October (load, onshore wind, solar, gas generation) and filled the wind, solar and residual load forecasts of 24 October that were missing. The training and validation data are unchanged. The German and Dutch prices of 19 December are still missing on SMARD.
  - `data/raw/fuel_2026-12-20.parquet`: gas price until 18 December, last CO₂ auction on 14 December (the auctions pause around the turn of the year); identical with `data/raw/fuel.parquet` in the overlap, no missing hours. Rewritten on 2026-12-21 with the same values; `fuel.py` now also stops when a price ends long before the data (7 days for gas, 25 for the CO₂ auctions), instead of carrying it forward.
  - Fixes for this: `smard.py` reused every cached week except the newest one, so the weeks that were incomplete at the download of 29 October would have stayed incomplete; a cached week now counts as final only when it was fetched at least 7 days after its end (test added). `fuel.py` has the option `--smard` for the file whose hours it fills.
- [x] **A2. ENTSO-E data** (done 2026-12-21). `src/spotforecast/data/entsoe.py` with tests (`tests/test_entsoe.py`), cached in `data/raw/entsoe/cache/`, written hourly next to the SMARD hours as `data/raw/entsoe_<date>.parquet`; nothing of it in the repository:
  - **forecasts of the neighbours** (API, token in `ENTSOE_API_KEY`): day-ahead forecasts of load, wind and solar of FR, NL, BE, AT, CH, CZ, PL and DK1 quarter hours averaged to hours, curves of variable blocks expanded. Downloaded on 2026-12-21 for October 2018 to 20 December 2026 (144 requests of one year each, 35 to 170 seconds per request; the platform often answers HTTP 599 and is asked again, logs `logs/download_entsoe_2026-12-20*.log`). Checks of coverage (train and validation): gaps of at most two days in the forecasts of FR, NL, CH, PL and DK1, which the preprocessing interpolates; the Czech wind forecast starts only in December 2026 and is not written; the Polish solar forecast starts on 10 April 2020 and is not offered in `configs/data_v4.toml`; the Dutch load forecast falls to under 1 GW at noon on sunny weekends of 2023, which is the Dutch load net of the solar generation behind the meter, not an error. Like the SMARD forecasts they are the last version of the day-ahead forecast, which may be published up to 18:00 on D-1: the documented limitation of the rules.
  - **installed capacity** per fuel of DE and FR, one value per year (API). Fixed on the way: a request for one year also returns the next year, which was counted twice; a fuel that a zone no longer reports (German nuclear from 2024) is now 0 instead of the last value. The values follow the known changes (German nuclear 9.5 GW until 2019, 4.1 GW in 2022 and 2023, 0 from 2024; lignite 21.3 to 15.2 GW, hard coal 25.0 to 16.0 GW, gas 31.4 to 38.6 GW from 2018 to 2025). Storage (B25) is reported for Germany only from 2025, with 11 GW at once, so it is left out of the dispatchable capacity, which would otherwise jump by 10 %.
  - **unavailability of generation units** of DE and FR **as known at 12:00 on D-1**: for every delivery day the last version of every outage message published until then; a cancelled or withdrawn version means no outage; installed minus available power, weighted by the share of the hour (tests: a revision published after the cutoff counts only for later days, a cancellation, parts of hours, the clock change, a forced outage published on day D). The API does not suit this: a query returns only the latest version of every message (in Germany about 880 messages a month, 80 % revised, half of them after the cutoff of their first day), and the earlier versions of one message take 25 to 140 seconds each (measured), weeks for eight years. The monthly files of the ENTSO-E **File Library** hold every version with its publication time; they need the user name and password of the ENTSO-E account (`ENTSOE_USERNAME`, `ENTSOE_PASSWORD`, "Where the user steps in"). For live forecasts the API is enough (at 12:00 on D-1 the latest version is the one in force).
    - **Done 2026-12-21** (`data/raw/entsoe-outages_2026-12-20.parquet`, 26 columns, no missing hour; log `logs/download_entsoe_outages_2026-12-21.log`): the folder is `UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1`, 102 monthly files from October 2018 to March 2027 (the months after the data, so that a later version that moves an outage is seen), about 1 to 2 seconds each; only the rows of DE and FR are cached (about 70 MB). Facts of the real files that the reader now follows: the file of a month holds the time slices in that month of every version, also of versions published years before; the publication time is `VersionPublicationTimestamp` (`UpdateTime` is the export time); there is no installed capacity, it comes from the master data of the units (`ProductionAndGenerationUnits_r3.1`, the value valid at the start of the slice; every row found one); German units are listed under the bidding zone or one of the four control areas, so all five are read; a production-unit message is left out in a month in which one of its generation units has its own message; the files do not quote (July 2021 has a comment that is a single quotation mark).
    - **Two errors found and fixed** on the first full run, where German summer months reached 55 GW of unavailable dispatchable capacity: (1) many messages exist twice with the same content under two message codes (2019: for the bidding zone and the control area), and operators open new messages for a unit instead of revising the old one; on 12 June 2019, 58 of 69 units with an outage were counted above their capacity, 32.6 GW too much. A message gives the capacity that remains available of a unit, so per unit and hour the unavailable capacity is now installed minus the smallest availability of the messages in force (the maximum, not the sum). (2) The publication times of two versions are sometimes in the wrong order by a second (a cancelling version 2 before version 1); the version in force is now the highest one published until the cutoff. Both with tests.
    - **Result** (yearly means, MW): German unavailable dispatchable capacity 13,300 to 18,100 (of about 100,000 to 118,000 installed), with the season of revisions (2019: 9,000 in winter, 27,800 in June); French nuclear 11,400 (2018) to 29,300 (2022, the year of the corrosion checks) and 16,400 to 18,300 from 2024; German nuclear 0 from 2024.
    - **Check against the Zenodo dataset 15204429** (Fusar Bassini, hourly availability of 384 German units from ENTSO-E and EEX messages, 2015 to 2024, CC BY 4.0; downloaded only for the check, not kept): the same code with the cutoff set after all versions ("final version") matches its ex-post series with a correlation of 0.95 to 0.99 for lignite, hard coal, gas and nuclear (2019 to 2024; means 6.11 against 6.15 GW for hard coal, 3.29 against 3.21 for lignite), so the installed capacities, the duplicates and the sum are right. The cutoff works in the expected order: from 12:00 on D-2 over 12:00 on D-1 to 12:00 on D and the final version, the mean and the agreement with the ex-post series rise (lignite: correlation 0.84, 0.92, 0.97, 0.98; mean 2.55, 2.98, 3.25, 3.29 GW), so the columns know less than the final version and no later version leaks in. The dataset's "real-time" series has a correlation of only 0.5 to 0.7 with every cutoff and follows a different definition.
  - the **margin** (installed dispatchable capacity minus unavailable minus forecast residual load) is a computed feature (`margin` in `features.py`), ready for the outage columns;
  - `configs/data_v4.toml`: the SMARD and fuel files of 2026-12-20, `data/raw/entsoe_2026-12-20.parquet` and `data/raw/entsoe-outages_2026-12-20.parquet`, with the preprocessing of every new column (test in `tests/test_pipeline.py`);
  - the publication times of the wind and solar forecasts stay unknown: the forecast files of the File Library (`GenerationForecastsForWindAndSolar_14.1.D_r3`) also hold only the last day-ahead value, with the time of the export (checked on November 2024); the limitation of the information set stays documented;
  - open: a free source of the day-ahead gas price of THE (none found so far; the TTF settlement stays the gas price).
- [x] **A3. Swiss price of day D** (checked 2026-12-21, confirmed by the user on 2026-12-21 under the condition that only what is normally known at 12:00 is used). The Swiss auction of EPEX SPOT is a local auction outside the European coupling: order book closure 11:00 on D-1, results from 11:10 (EPEX trading brochures of March 2021, February, July and December 2024; EEX Transparency glossary). The same time already in 2011 (a Nord Pool notice of a delay "to 12:14 instead of 11:10"); no change in between was found. Quarter hours: since delivery day 4 November 2025 the Swiss day-ahead market has 15-minute products, the auction stays at 11:00 (secondary source); SMARD's hourly price stays the mean. Exceptions: delays happen, e.g. on 26 June 2024, when the Swiss results came at 14:22 after a failure at EPEX; such days are rare, the backtest uses the price, live operation falls back to the Swiss price of D-1 when the one of D is missing at 12:00. The column is now a legitimate input for day D: `EARLY_PRICES = ["price CH"]` in `src/spotforecast/data/smard.py`, which the leakage tests in `tests/test_pipeline.py` take out of the forbidden inputs of day D (a test makes sure it is the only neighbour price); `data/README.md` explains it. The fallback to the price of D-1 belongs to the live script (E1). First look on the training and validation data (2026-12-20): the Swiss price of D alone has an MAE of 23.8 €/MWh on the validation year (the price of D-1: 31.2), correlation 0.71; in the German hours above 250 €/MWh it is 201 on average against 379, in the negative hours it stays positive. It carries the level of day D, hardly the spikes; whether it adds to the other inputs decides B1.
- [x] **A4. Derived inputs** (2026-12-21, computed features in `src/spotforecast/data/features.py`, tested in `tests/test_pipeline.py`):
  - (a) **`corrected forecast load`**: the load forecast plus the mean error of the same hour on D-2 to D-8; every error used is at least 48 hours old and so known at 12:00 on D-1 for every hour of D (test: changing the measured load from D-1 on does not change it). The simplest leak-free form of the correction; a model of the error that also uses the morning of D-1 is a refinement for B1 if this helps.
  - (b) **`gas marginal cost`** = (gas price + 0.202 t/MWh × CO₂ price) / 0.5 and **`lignite marginal cost`** = 1.1 t/MWh × CO₂ price + 5 €/MWh, in €/MWh of electricity, used shifted like the prices (`_lag12`); 0.202 t per MWh of gas at an efficiency of 50 % makes 0.404 t per MWh of electricity, not the 0.37 of the plan, so that fuel and CO₂ share one efficiency. For a linear model they are combinations of the prices it already has; they matter for trees and networks. **Hard coal is left out**: the coal future on Yahoo Finance (MTF=F) ends on 26 December 2025 and the contract months are not listed, so the whole year 2026 is missing; no other free daily source was found. A candidate is the monthly coal price of the World Bank (Pink Sheet, CC BY 4.0, published at the start of the next month), to be tested in B1 only if the gas and lignite costs help.
  - (c) **`forecast residual load ramp`**: the change of the forecast residual load from the hour before (Trebbien et al. 2023).
- [x] **A5. Yardstick in code** (2026-12-21): `src/spotforecast/backtest.py` (tests `tests/test_backtest.py`). Unscaled day windows (`day_data`), a walk-forward with retraining every month, week (from Monday) or day on all days before the period, weights of the training days (`recency_weights`, $w_t = (1-\gamma)^{T-t}$ with $1/\gamma$ = the effective memory), the seasonal naive forecast (D-7 on Monday, Saturday and Sunday, D-1 otherwise), forecast tables per hour with quantile columns, the metrics of the rules (`metrics`: MAE, RMSE, rMAE, bias, MAE of the hours above 250 and below 0 with hits and false alarms, CRPS and pinball loss of the outer quantiles; `brier`, `reliability`; `by_period` per quarter or month; `compare`: the change per quarter for the 3-of-4 rule and Diebold-Mariano), saved per period so that a run continues after an interruption; `fit_lgbm` takes weights per day. Check against model v3: LightGBM v3 with monthly refits, seed 1, on the validation year forecasts exactly the same days and prices as `walk_forward.py` of phase 3 and has an MAE of 13.59 against 13.66; the forecasts differ by 2.9 €/MWh per hour on average because LightGBM puts a bin boundary at 0, which is the mean in the scaled data of phase 3 and 0 €/MWh in the unscaled data (inputs identical up to 0.004 MW, scaling the target changes nothing). So the reference of B is recomputed with this module.
- [x] **A6. Model code, without choices** (done 2026-12-22). LEAR (`src/spotforecast/models/lear.py`, as in the benchmark: a LASSO per hour on the prices of D-1, D-2, D-3 and D-7 and the exogenous forecasts, penalty by LARS and AIC, the mean of the windows 8 weeks, 12 weeks, 3 and 4 years, recalibrated daily) and NBEATSx (`src/spotforecast/models/nbeatsx.py`, own implementation: the interpretable configuration with trend, daily seasonality and exogenous basis, a backcast of 168 hours, outputs for a point, several quantiles and a Johnson SU distribution, a warm-start mode), each with tests and a sanity check; the time of one NBEATSx fit on the laptop CPU and a Colab GPU, which sets the budget of C. Runs while A2 waits for the token.
  - **LEAR** (`src/spotforecast/models/lear.py`, `tests/test_lear.py`, config `configs/lear_benchmark.toml`): inputs and transformation as in epftoolbox (median and MAD, then asinh); the penalty by the AIC on the LARS path with the variance of the target as noise variance, as in the scikit-learn versions of the benchmark (newer versions need it given, also for the windows of 56 and 84 days with fewer days than inputs); the windows' models keep 4 to 17 inputs per hour. One recalibration (4 windows × 24 hours) takes 8 seconds, daily over the validation year about 50 minutes. Check with monthly recalibration and the benchmark inputs (load forecast, forecast residual load, calendar; no fuel prices): MAE 14.60 on the validation year, rMAE 0.474 (LightGBM v3 monthly: 13.4). **Daily recalibration** (the way of the benchmark; 2026-12-21, about 1.5 hours next to other runs; `logs/backtest_lear_benchmark_day.log`, forecasts `logs/backtest/lear_lear_benchmark_day.csv`): MAE **13.82**, RMSE 29.32, rMAE 0.449, bias −0.74; per quarter 12.37, 12.65, 16.98, 13.26 (monthly: 13.21, 12.93, 18.17, 14.08); MAE in the extreme hours 45.9 (monthly 48.0), spikes above 250 €/MWh hit 8 of 94 without a false alarm (monthly 3 with 1), negative hours hit 211 of 459 with 10 false alarms (monthly 199 with 16). Against monthly recalibration: 0.78 better, better in all 4 quarters, Diebold-Mariano p < 0.0001. So LEAR gains clearly from the daily refit, with the benchmark inputs alone (no fuel prices, no neighbours) close to LightGBM v3; which interval LEAR keeps is decided in C2. Once during the year scikit-learn's LARS warned of an overflow in a division (a step with an almost collinear input); the run is otherwise normal.
  - **NBEATSx** (`src/spotforecast/models/nbeatsx.py`, `tests/test_nbeatsx.py`): stacks of trend (polynomial of degree 2), daily profile (11 harmonics of 24 hours) and exogenous basis, doubly residual; outputs point (MAE, MSE or Huber), 7 quantiles (pinball, sorted) or Johnson SU (log-likelihood, checked against scipy); median and MAD normalization, optionally asinh; Adam with the learning rate halved three times, early stopping on the last 56 days of the training data (not trained on), weights of the days, warm start. In `backtest.py` with `--model nbeatsx`. Laptop CPU (6 threads), 2.9 million parameters with the benchmark inputs: about 40 ms per step of 128 days, a fit of 3000 steps about 2 minutes; after only 300 steps the MAE on April 2024 is 10.5 (LightGBM v3 with monthly refits: 10.4). Monthly refits over two years with 3 seeds would take about 2.5 hours on the CPU; weekly ones belong on the GPU.
    - **Time of one complete fit** (`python scripts/time_nbeatsx.py --config <config>`: trained on the days before the validation year with early stopping, evaluated on April 2024; 2026-12-21, laptop CPU, 6 threads): with the inputs of `lgbm_v3` 1,800 steps (best step 800), 68 seconds, MAE 16.0; with the benchmark inputs of `lear_benchmark` 2,000 steps (best 1,000), 78 seconds, MAE 12.0. So one year with refits every month / week / day takes about 0.25 / 1.1 / 7.5 hours per seed on the CPU. The difference of the inputs is one month and no decision, but a hint for C: `lgbm_v3` has no calendar of day D, which the NBEATSx gets only through its inputs (LightGBM gets it otherwise). Fits of only 200 steps scatter between 15 and 32 €/MWh with the `lgbm_v3` inputs, too few for any comparison. 
    - **Colab GPU** (Tesla T4, 2026-12-22, run by the user after the setup cell that copies the data files from Drive): one fit takes 10 to 11 seconds, 7.4 to 8.8 ms per step, about 7 times faster than the laptop CPU; the outputs cost about the same (point 7.9, quantiles 8.2, Johnson SU 8.8 ms per step). MAE on April 2024 (one month, one seed, no decision): benchmark inputs point 11.27, quantiles (median) 10.41, Johnson SU 11.79; `lgbm_v3` inputs 15.92 (CPU 15.95), so the missing calendar of day D shows again. Two observations for C3: (1) on the GPU early stopping chose step 200 to 300 and stopped after 1,200 to 1,300 steps, on the CPU the same fit chose step 1,000 (MAE 11.98 against 11.27): floating-point differences change the path, so runs that are compared must run on the same device (as the rule of phase 3); (2) the best step lies before the first halving of the learning rate, so the validation part (the last 56 days of the training data) decides early; the early-stopping set is a question of C3 (d).

### Stage B: shared training decisions (LightGBM, locally)

- [x] **B1. Feature groups**: outages and margin, forecasts of the neighbours, Swiss price of D, corrected load forecast, marginal costs (instead of or next to the raw gas and CO₂ prices), ramps. Forward selection as in P4b, monthly refits as in model v3, the rules of the feature groups and the spike criterion.
  - **Code** (2026-12-22). `configs/feature_selection_v4.toml`: LightGBM with the settings of v3 on `data_v4`, retrained every month over the validation year, the mean of seeds 1 to 3; the start is the input of model v3 (base, `austria`, `fuel`), the 9 new groups are `calendar` (with `monday`), `outages` (German unavailable dispatchable, French unavailable nuclear capacity), `margin`, `swiss_price` (history and day D), `corrected_load`, `ramp`, `france` (load, wind and solar forecasts), `other_neighbours` (one new computed column, the forecast residual load of NL, BE, CH, CZ, PL and DK1 together) and `marginal_costs`. `src/spotforecast/studies/selection.py` with `scripts/select_features.py` (tests `tests/test_selection.py`): forward, the group that lowers the MAE most and passes the rule (0.1 €/MWh and 3 of 4 quarters); then backward, every group of the result has to pass the same rule against the result without it, else the cheapest is removed, so "marginal costs instead of the raw prices" is decided by the data; the spike criterion is flagged per step (extreme MAE more than 1 €/MWh higher, or more false alarms). Saves every set and every month, continues after an interruption. Check: the start on `data_v4` gives with seed 1 exactly the MAE of LightGBM v3 in the backtest, 13.59, so the new files do not change the validation year; one set takes 50 seconds per seed, the whole selection about 30 to 40 sets, **about 1.5 hours on the laptop**.
  - **Where it runs**: LightGBM uses the CPU, not the GPU; the laptop has 12 threads, a free Colab runtime 2, so B runs on the laptop (on Colab about 3 to 5 times longer).
  - **Run** (2026-12-22, laptop, 73 minutes, 34 sets; `logs/select_features_v4.log`, every set with its metrics in `logs/feature_selection_v4.csv`, the forecasts in `logs/backtest/feature_selection_v4/`). Start, the input of model v3 with the mean of 3 seeds: MAE 13.40. Forward: (1) `other_neighbours` 13.40 → 12.97, (2) `margin` 12.97 → 12.71, (3) `ramp` 12.71 → 12.59, each better in 4 of 4 quarters; then no group passes the rule (next to the three: `france` 12.59, `marginal_costs` 12.60, `outages` 12.63, `calendar` 12.68, `corrected_load` 12.70, `swiss_price` 12.87). Backward: every group stays; without it the MAE would be 13.20 (`fuel`), 13.06 (`other_neighbours`), 12.91 (`margin`), 12.87 (`austria`), 12.71 (`ramp`), each worse in 4 of 4 quarters.
  - **Result**: the groups `austria`, `fuel`, `margin`, `ramp`, `other_neighbours`. MAE **12.59** against 13.40 (−0.81, −6 %), per quarter 11.21, 11.13, 15.26, 12.79 (start 11.53, 11.68, 16.47, 13.97); RMSE 26.22 (28.02), bias −0.90 (−0.73); MAE in the extreme hours 38.7 (41.2), spikes above 250 €/MWh hit 25 of 94 (14) with 18 false alarms (21), negative hours hit 283 of 459 (290) with 72 false alarms (69). Inputs: features `Spot`, `forecast residual load`, `AT forecast load`, `AT forecast onshore wind`, `AT forecast solar`, `gas price_lag12`, `CO2 price_lag12`, `margin`, `forecast residual load ramp`, `neighbours forecast residual load`; the same as targets (inputs of day D) without the two fuel prices.
  - **Spike criterion**: one flag, at `margin`: 2 more false alarms (spikes 20 → 17, negative hours 70 → 75; negative hours hit 291 → 286, spikes hit 22 → 24), extreme MAE 39.3 → 39.2. The extreme error hardly changed, so it did not fall through more false alarms, and the gain of 0.26 lies in the ordinary hours of all four quarters. In the result the flag turns round: without `margin` the MAE would be 12.91 instead of 12.59 with 97 instead of 90 false alarms (spikes 22, negative hours 75). Margin measures scarcity, so it helps at the spikes and slightly hurts at the negative hours. **Decided by the user on 2026-12-22: the group stays; B1 is closed.**
  - **Observations** (no decisions):
    - `outages` is the best group for the extreme hours, not for the MAE: next to the result it lowers the extreme MAE from 38.7 to 38.1, hits 30 instead of 25 spikes with 80 instead of 90 false alarms and moves the bias from −0.90 to −0.05; MAE +0.04, better in 2 of 4 quarters. A candidate where the tails count: the quantile models and the spike probability of C.
    - `swiss_price` was the second best group of the first round (13.20, better in 3 of 4 quarters), with a bias of −3 to −4 €/MWh and a much worse second quarter of 2024 (13.81 against 11.53). The data are complete (no gaps, no constant stretches); the cause is the market: from June to August 2024 the Swiss price was 23 to 29 €/MWh below the German one per month, while in the training years it was mostly above (up to 45 €/MWh, about equal in summer 2023). The model takes the Swiss level as the German level, and this relation moved. Next to `other_neighbours`, which contains the Swiss forecast residual load, it no longer helps.
    - `marginal_costs` does not beat the raw prices (12.60 against 12.59 next to the result), and the backward step keeps the raw gas and CO₂ prices; so the monthly coal price of the World Bank (A4 b) is not tested.
    - `corrected_load` does not help, so the refinement of the correction (A4 a) is dropped; `calendar` does not help LightGBM (NBEATSx gets the calendar of D anyway, C3 f); `france` adds nothing next to `other_neighbours` (alone −0.12).
- [x] **B2. Target transformation**: the price level as in v3; the price minus its long-term seasonal component, extrapolated into day D with a first forecast (Chęć, Uniejewski and Weron 2025); asinh after a normalization by median and MAD. Measured on LightGBM and LEAR, because the evidence is for linear models and the anchor to D-1 lost for LightGBM in phase 3; the spike criterion decides with.
  - **Prepared 2026-12-22; run 2026-12-22 on the laptop, 60 minutes** (`logs/target_transform_v4.log`, metrics in `logs/target_transform_v4.csv`, forecasts in `logs/backtest/target_transform_v4/`). `src/spotforecast/studies/transforms.py` with `scripts/transform_target.py` (tests `tests/test_transforms.py`), config `configs/target_transform_v4.toml`; the models with the inputs of B1 in `configs/lgbm_b1.toml` and `configs/lear_b1.toml` (LEAR with the calendar of D as always, without the fuel prices, which LEAR does not take as history-only inputs). Four variants per model, each retrained every month as in B1:
    1. **level**; for LEAR inputs and target normalized by median and MAD without the asinh (`Median` in `lear.py`), so that only the asinh differs;
    2. **asinh** after the normalization by median and MAD, $y = \operatorname{asinh}\big((P - \mathrm{Med}) / (1.4826\,\mathrm{MAD})\big)$, transformed back with sinh; LightGBM transforms the price inputs and the target with the statistics of the training targets (trees do not change under a monotone transformation of an input, only of the target);
    3. **seasonal**: the price minus its long-term seasonal component $T$, as in the study: the centered moving average of the hourly price over $n$ days, $T_t = \frac{1}{24n+1}\sum_{j=-12n}^{12n} P_{t+j}$, the window shrinking at the ends of the series; for the training days in-sample over all prices before the period, for day D on the prices before D extended by a first forecast of D from the same model without the decomposition (its last 24 values are $T$ of D). The model learns $P - T$ in its price inputs and its target, the forecast adds $T$ of D back. The forecast is the mean over the windows $n$ = 1, 7, 28, 56 and 91 days (the study's "-MA"; the single windows are reported, not chosen). For the trees this means forecasting a deviation from the current level instead of a level they cannot extrapolate;
    4. **seasonal asinh**: 3 with the asinh of the remaining part, the form of the study.
  - Each variant against the level of the same model with the rule of B (0.1 €/MWh, 3 of 4 quarters) and the spike criterion; if LightGBM and LEAR disagree, it is discussed. The level of LightGBM is the result of B1 computed again (it has to give 12.59).
  - From the study (Chęć, Uniejewski and Weron 2025, arXiv 2503.02518; EPEX 2019 to 2023, LEAR recalibrated daily on 1456 days): MAE 14.76 without the decomposition, 15.81 with the component of the last day copied into day D, 14.12 with the extrapolation (-MA; wavelets 14.06, the mean of both 13.82); the RMSE fell by up to 15 %; extending with the prices of D-1 instead of a forecast was worse. Wavelets are left out here (one more package for a similar result).
  - Checks: the tests (the forecast of a day does not change when the prices from that day on change; the forecast is the remaining part plus $T$ of the extended series; the rolling mean of the price loses the same component as the price; a constant price is all component; asinh and the median normalization invert); a short run over April and May 2024 goes through every variant (a test of the code, no decision). LightGBM takes 3.5 seconds per fit, LEAR with these inputs 12 seconds per recalibration; the whole study **about 1 hour on the laptop** (LightGBM with 3 seeds about 2 + 2 + 11 + 11 minutes, LEAR about 2.5 + 2.5 + 12 + 12 minutes).
  - **Result**: the level of LightGBM gives again exactly the result of B1 (MAE 12.59, the same extreme hours and false alarms), so the new code does not change the forecast without a transformation.

    | Model | Variant | MAE | RMSE | Bias | Extreme MAE | Spikes hit / false alarms | Negative hours hit / false alarms | Better quarters | DM p |
    |---|---|---|---|---|---|---|---|---|---|
    | LightGBM | level | 12.59 | 26.22 | −0.90 | 38.7 | 25 / 18 | 283 / 72 | | |
    | LightGBM | asinh | 12.34 | 27.29 | −1.73 | 40.2 | 9 / 7 | 282 / 62 | 3 | 0.058 |
    | LightGBM | seasonal | 12.85 | 25.83 | −0.25 | 39.0 | 26 / 18 | 334 / 64 | 2 | 0.89 |
    | LightGBM | seasonal asinh | 12.81 | 27.03 | −0.58 | 40.3 | 16 / 4 | 316 / 63 | 0 | 0.86 |
    | LEAR | level | 14.66 | 28.95 | −2.91 | 42.0 | 12 / 9 | 272 / 45 | | |
    | LEAR | asinh | 14.42 | 30.06 | −1.62 | 48.0 | 3 / 0 | 185 / 14 | 3 | 0.13 |
    | LEAR | seasonal | 14.67 | 28.77 | −1.31 | 41.7 | 17 / 15 | 271 / 44 | 1 | 0.52 |
    | LEAR | seasonal asinh | 14.40 | 29.32 | −0.33 | 45.9 | 7 / 0 | 197 / 17 | 3 | 0.12 |

    Both models give the same picture: the asinh lowers the MAE by about 0.25 €/MWh in 3 of 4 quarters (not significant at 5 %), but the error at the spikes grows (LightGBM: MAE above 250 €/MWh 163.9 → 172.3, mean forecast in these hours 230 → 209 €/MWh at a true mean of 379; ordinary hours 10.82 → 10.45; negative hours unchanged at 13.1). The RMSE rises by 4 %, and the spikes hit fall from 25 to 9 (LEAR 12 to 3). The cause is the squared error in the transformed scale: the model forecasts about the mean of $\operatorname{asinh}(P)$, and $\sinh$ of that mean lies below the mean of $P$ where the distribution has a long upper tail (Jensen's inequality). A quantile does not have this problem: the quantile of $\sinh(Y)$ is $\sinh$ of the quantile of $Y$, so for the quantile models of C the asinh is still an open candidate.
  - The **seasonal component** does not pass for either model: LightGBM −0.26 €/MWh (2 of 4 quarters; better in the fourth quarter of 2024, 14.80 against 15.26, much worse in the first of 2025, 14.24 against 12.79), LEAR −0.01; with the asinh it is 0.02 better than the asinh alone for LEAR, a tie that the cheaper variant wins. The single windows are all worse than the mean over the windows, the short ones by far (1 day: LightGBM 15.19). So the result of the study does not carry over here. Possible reasons, not tested: the study recalibrates daily on 1456 days over 2019 to 2023 with the large level shifts of the energy crisis, here the models are retrained monthly on all days before over a calmer year, and the inputs of B1 (gas and CO₂ price, margin, residual loads) already carry the level.
  - **Spike criterion**: the asinh passes the rule of B for both models but raises the extreme MAE by 1.5 (LightGBM) and 6.0 €/MWh (LEAR), more than 1 €/MWh, so it is put to the user (2026-12-22). **Decided by the user on 2026-12-22: the level stays for the point forecasts**, because the gain in the ordinary hours is paid with the spikes, which the user named the most important prices (section "Literature" of phase 3); the asinh is tested again for the quantile models in C1 and C2 and for NBEATSx in C3 (f). The seasonal component is dropped. B2 is closed.
- [x] **B3. Weighting of the training days × retraining interval**, as a grid with one seed, the finalists with three:
  - weights: none; recency, $w_t = (1-\gamma)^{T-t}$ with an effective memory of 1, 2 and 4 years; similarity of the days (nearest neighbours in gas price and residual load); averaging of models on the last 1, 2 and 4 years and on all days;
  - intervals: month, week, day (LightGBM about 1, 4 and 25 minutes per seed and year).
  - **Prepared 2026-12-22; run started 2026-12-22 on the laptop** (`logs/retraining_v4.log`, metrics in `logs/retraining_v4.csv`, forecasts in `logs/backtest/retraining_v4/`; the user kept the 730 similar days). `src/spotforecast/studies/retraining.py` with `scripts/retraining.py` (tests `tests/test_retraining.py`; the run was started as `python -m spotforecast.retraining` before the clean-up, with the same code; a resumed run is `python -u scripts/retraining.py --study retraining_v4`), config `configs/retraining_v4.toml`; LightGBM `lgbm_b1` (the inputs of B1, the price level of B2). Six weightings times three intervals, 18 cells with seed 1; then the 3 best cells by the MAE and the reference (no weighting, monthly, the result of B2) with seeds 1 to 3. The weightings:
    1. **none**;
    2. **recency** $w_a = (1-\gamma)^a$ for a day of age $a$ days, $\gamma = 1/(365.25\,m)$, effective memory $m$ = 1, 2 and 4 years;
    3. **similar days**: the 730 training days nearest to the first forecast day of the period weigh 1, the others 0, in the gas price (its last known value) and the mean forecast residual load of day D, as in Serafin and Nitka (2025). The distance is Euclidean after dividing each input by 1.4826 times its median absolute deviation on the training days, not by its standard deviation, which the gas crisis inflates. With the standard deviation, the days chosen for 1 April 2024 (gas 27 €/MWh) had gas prices from 3.5 to 78.6 €/MWh; with the MAD they range from 3.5 to 52.9 and no day of 2022 is chosen. With daily retraining the reference is day D itself, with monthly retraining the first day of the month;
    4. **window average**: the mean of models on the last 365, 730 and 1461 training days and on all of them (Hubicka, Marcjasz and Weron 2019).
  - Decision: through the finalists from the cheapest (month before week before day, then the order above); a finalist replaces the current choice, at first the reference, only if it passes the rule of B against it, so the cheaper cell wins a tie; the spike criterion for every cell and every replacement.
  - Checks: the tests (the similar days computed again from the raw hours; they do not change when the data after the first forecast day change; the window average fits each window once and averages; the study config builds every weighting); a short run over 1 to 7 April 2024 through all 18 cells, the finalists and the decision (a test of the code, no decision); equal training days give equal forecasts (month, week and day are identical on 1 April, so LightGBM is deterministic). Measured: 3.5 seconds per fit, 10 seconds per refit of the window average; the grid about 3.3 hours (month 6 minutes, week 24 minutes, day 2.8 hours), the finalists another 0.1 to 3.5 hours depending on their interval. A run for the night; it continues where it stopped.
  - **Why weekly is a candidate**: recent networks on German prices are retrained weekly to save compute (NBMLSS, QNBM), the benchmark retrains daily; a direct comparison of the two was not found. For LightGBM each shorter interval gained about 0.2 €/MWh so far (validation year: never 13.86, every quarter 13.63, every month 13.39).
  - **What retraining can do for spikes**: it changes the parameters, not the inputs. It helps when spikes come in episodes (they do, notebook 07) and when the level moves; a spike that the inputs do not show is not hit by a model retrained daily either. The spike criterion is therefore reported for every interval.
  - **Run.** The grid and the reference with three seeds took 221 minutes (`logs/retraining_v4.log`). The run stopped on 2026-12-22 at 19:19, in the second seed of the first finalist, because background processes end with the session that started them; it was resumed on 2026-12-23 at 01:51 (`logs/retraining_v4_resume.log`), the cache gave every finished number again identically. To finish in the night, the remaining seeds of the other two finalists were computed in up to three more processes into the same cache (a helper that calls the same `walk_forward` with the same functions and folders; the periods were split so that no two processes computed the same day). The finalists were done at 05:44, after 233 minutes of the resumed run; the metrics are in `logs/retraining_v4.csv`, the forecasts of the finalists with three seeds in `logs/backtest/retraining_v4/<cell>_seeds3.csv`.
  - **Result**, the finalists with seeds 1 to 3 against the reference with the same seeds:

    | Cell | MAE | Per quarter | RMSE | Bias | Extreme MAE | Spikes hit / false alarms | Negative hours hit / false alarms | Seeds |
    |---|---|---|---|---|---|---|---|---|
    | month, no weights (reference) | 12.59 | 11.21, 11.13, 15.26, 12.79 | 26.22 | −0.90 | 38.7 | 25 / 18 | 283 / 72 | 12.68, 12.86, 12.74 |
    | week, window average | 11.77 | 10.06, 10.63, 14.39, 12.03 | 24.47 | −0.97 | 34.5 | 29 / 18 | 302 / 71 | 11.81, 11.78, 11.84 |
    | day, recency 1 year | 11.70 | 9.92, 10.27, 14.99, 11.62 | 25.48 | −0.99 | 37.0 | 28 / 20 | 323 / 80 | 11.77, 11.88, 11.83 |
    | day, window average | **11.65** | 9.92, 10.44, 14.75, 11.50 | 24.54 | −0.77 | 34.4 | 41 / 27 | 305 / 74 | 11.71, 11.66, 11.70 |

    The decision, from the cheapest finalist on: (1) the weekly window average replaces the reference, +0.82 €/MWh, better in 4 of 4 quarters, DM p < 0.001, no flag (extreme MAE −4.2, spikes hit 25 → 29 with the same 18 false alarms); (2) the daily recency of one year stays out against it, +0.08 (flags: extreme MAE +2.6, 11 more false alarms); (3) the daily window average replaces the weekly one, +0.12, better in 3 of 4 quarters (worse in the fourth quarter of 2024, 14.75 against 14.39), DM p 0.19, **flag: 12 more false alarms** (101 against 89).
  - **The flag.** Against the weekly window average, the daily one hits 41 instead of 29 of the 94 spikes and raises 27 instead of 18 false alarms above 250 €/MWh (negative hours: 3 more hits, 3 more false alarms); of its forecasts above 250 €/MWh 60 % are right, against 62 %. The error in the extreme hours stays the same (34.4 against 34.5; in the hours above 250 €/MWh 151.8 against 150.2, the mean forecast there 258 against 246 €/MWh at a true mean of 379), the gain lies in the ordinary hours (10.11 against 10.23) and the negative ones (10.39 against 10.80). December 2024, the month of the Dunkelflaute, is worse (19.31 against 18.25). It is the case of `margin` in B1: the false alarms rise, the extreme error does not, and more spikes are hit.
  - **Decision** (proposed in the night, **confirmed by the user on 2026-12-23**): **the daily window average**, LightGBM retrained every day as the mean of four models trained on the last 365, 730 and 1461 days and on all days before, as the rule and the precedent of B1 give it; the spikes, which the user named the most important prices, are hit more often at the same precision. The alternative is the weekly window average: 0.12 €/MWh worse and not significantly so, better in December 2024, with 53 instead of 365 refits a year (at 10 seconds per refit of the window average about 9 minutes against an hour per seed and year on the free laptop; in the night, next to the other runs, the daily one took 1.7 hours per seed). With the proposal the configs of stage C that run LightGBM in the setting of B get `interval = "day"` and the weighting `window average`.
  - **Observations**: the window average is the best weighting at every interval (month 12.27, week 11.81, day 11.71 with seed 1), recency of one year the second best at week and day, but with 19 to 24 more false alarms; the similar days help only with daily retraining (11.89) and are much worse monthly and weekly (13.69, 13.01; presumably because the 730 days are chosen for the first day of the period and fit its later days less); with weights the shorter interval gains (window average: month 12.27, week 11.81, day 11.71; recency of one year: 12.56, 12.05, 11.77), without weights week and day are about equal (12.50, 12.53).
- Result of B: the data config of v4 (inputs, target, weights, interval), used by every model of C: the inputs of B1 (`configs/lgbm_b1.toml`, `configs/lear_b1.toml`), the price level of B2, and for LightGBM the daily window average of B3 (decided 2026-12-23). LEAR is recalibrated every day on four windows by construction (C2). **Stage B is closed.**

### Stage C: the training of each model (validation year)

- [x] **C1. LightGBM v4**: the loss (table "Losses" below; v3 used the squared error), `linear_tree`, a small tuning; quantile models (one per quantile level) for the combination, with and without the asinh of the target (B2: a quantile transforms back without bias, a mean does not); three seeds.
  - **Prepared 2026-12-23 and started in the night** next to B3 and C2, with a lower priority (log `logs/lgbm_variants_v4.log`, metrics `logs/lgbm_variants_v4.csv`). Two steps, because one variant with three seeds costs about 4 minutes with monthly retraining but hours with the weekly or daily interval of B3: (1) the **screen** with monthly retraining without weights (`configs/lgbm_variants_v4.toml`), (2) the candidates that pass are **confirmed with the interval and weighting of B3** by the same rule, so the decision is taken in the setting in which the model runs.
    - **Point variants**, in this order, each against the choice so far, by the rule of a model change (0.5 €/MWh, every seed better): the squared error of v3 (reference); the absolute error (`regression_l1`, it estimates the median, which the MAE rewards); Huber with $\delta = 20$ €/MWh (about 80 % of the errors of B1 lie within it); `linear_tree`, linear models in the leaves so that a tree can follow a level it has not seen, with a ridge penalty of 10 and 100 (without one April 2024 got worse, 11.9 against 10.2); a small tuning: 15 leaves with at least 50 days per leaf, 63 leaves, 1,000 trees with a learning rate of 0.02.
    - **Quantile variants**: one LightGBM per level of `QUANTILES` (23, the pinball loss of the level, objective `quantile`), sorted so that they do not cross; on the price level and on the asinh scale, decided by the CRPS with the rule of B; seed 1 for the cost (23 models per refit).
  - **Result of the screen, point variants** (2026-12-23, laptop, 47 minutes next to B3 and C2; forecasts in `logs/backtest/lgbm_variants_v4/`). The reference gives again exactly the result of B1 (MAE 12.59, the same extreme hours and false alarms). **No variant passes the rule of a model change**:

    | Variant | MAE | Seeds 1, 2, 3 | Better quarters | DM p | Extreme MAE | Spikes hit / false alarms | Negative hours hit / false alarms |
    |---|---|---|---|---|---|---|---|
    | squared error (v3) | 12.59 | 12.68, 12.86, 12.74 | | | 38.7 | 25 / 18 | 283 / 72 |
    | absolute error | 12.86 | 13.18, 13.06, 12.98 | 1 | 0.91 | 39.6 | 23 / 13 | 340 / 101 |
    | Huber, δ = 20 | 12.86 | 12.90, 12.93, 12.93 | 1 | 0.95 | 39.5 | 24 / 12 | 320 / 71 |
    | linear trees, λ = 10 | 12.44 | 12.88, 12.82, 12.60 | 3 | 0.085 | 39.9 | 30 / 11 | 308 / 67 |
    | linear trees, λ = 100 | 12.35 | 12.48, 12.53, 12.85 | 4 | 0.012 | 38.8 | 30 / 16 | 312 / 67 |
    | 15 leaves, 50 days per leaf | 13.25 | 13.37, 13.39, 13.36 | 0 | 1.00 | 40.5 | 18 / 13 | 293 / 67 |
    | 63 leaves | 12.34 | 12.49, 12.58, 12.48 | 4 | < 0.001 | 38.6 | 26 / 19 | 283 / 64 |
    | 1,000 trees, learning rate 0.02 | 12.55 | 12.63, 12.60, 12.63 | 2 | 0.25 | 39.3 | 25 / 20 | 288 / 75 |

    - The absolute error and Huber are 0.27 worse although the MAE rewards the median; they are better only in the first quarter of 2025 (12.07 and 12.21 against 12.79) and forecast negative prices much more often (the absolute error: 101 instead of 72 false alarms below 0 €/MWh). A possible reason, not tested: with the absolute error every tree only sees the sign of the residuals, so the boosting learns slower with the 300 trees and the learning rate of v3, which were tuned for the squared error.
    - 63 leaves and linear trees with λ = 100 each gain about 0.25 €/MWh in all four quarters (DM p < 0.001 and 0.012), half of the threshold; the linear trees hit 30 instead of 25 spikes at the same extreme MAE, but one of their seeds (12.85) is not better than the reference (12.59 for the mean of its seeds, 12.76 for its average seed). Whether both together reach 0.5 is tested once, in the setting of B3 (the decision below).
    - **Decision** (2026-12-23; the user left C1 to my recommendation and asked for an exact reason): **the combination of 63 leaves and linear trees with λ = 100 is tested once, directly in the setting of B3** (retrained every day with the window average; `configs/lgbm_members_v4.toml`, variant `leaves_63_linear`), against the daily window average with the settings of v3 (11.65), by the rule of a model change and the spike criterion. If it fails, the point LightGBM keeps the settings of v3 (squared error, 300 trees, learning rate 0.05, 31 leaves, 20 days per leaf). The reasons:
      1. Both gains look real, not like noise: each is better in 4 of 4 quarters (DM p < 0.001 and 0.012), and the two change different things (finer interactions; a linear model in each leaf, which can follow a price level the tree has not seen), so they may add up.
      2. The objection of the night was that a combination chosen after seeing the results is a selection on the validation year. Testing it only once, with the threshold fixed beforehand, answers it: one more test at 0.5 €/MWh with every seed passes by chance only if the true gain lies close to the threshold, and then the change costs little. No further combination and no grid follow.
      3. The decision is taken where the model runs. The daily retraining with the window average already follows the level (+0.94 against monthly), which is the purpose of the linear trees, so their gain may shrink there; a test in the monthly screen would not show this.
      4. The laptop is free while NBEATSx runs on Colab: measured about 4 hours with four processes (each day fits four models with linear trees); the warm-up year of C5 follows only if it passes.
      - **Run** (logs `logs/lgbm_members_v4_combo_q1.log` to `q4.log`): started at 09:15 in four processes of one quarter each; they ended at about 12:00 with the session that had started them, after seeds 1 and 2 and 41 days of seed 3 (every saved day checked: none broken). Resumed at 12:05 as processes of their own, which do not end with the session (`logs/lgbm_members_v4_combo_resume_q1.log` to `q4.log`). Seeds 1 and 2: 11.45 and 11.47 against 11.71 and 11.66 of the reference with the same seeds, the mean of the two 11.39 against 11.66, a gain of about 0.26, better in 4 of 4 quarters with seed 1 and in 3 of 4 with seed 2; for the threshold the mean of three seeds would have to reach 11.15.
      - **Beyond the MAE** (seeds 1 and 2 of both, a look asked for by the user, no decision): the combination hits more spikes with fewer false alarms (46 / 22 against 39 / 27 of 94 hours above 250 €/MWh; negative hours 305 / 55 against 302 / 77) and is better in the ordinary hours (9.74 against 10.12 between 0 and 250 €/MWh), but its errors at the extremes are larger: extreme MAE 35.75 against 34.36 (+1.4, a flag of the spike criterion), MAE 160 against 151 in the hours above 250 €/MWh and 172 against 152 in the hours it forecasts above 250, RMSE 25.20 against 24.57. Presumably the linear models in the leaves carry the slope beyond the training range and overshoot when they forecast a spike. As a second LightGBM member of D it adds nothing: the errors of the two correlate with 0.95, and their mean (11.43) is not better than the combination alone (11.39).
      - **Result** (2026-12-23, `logs/lgbm_members_v4.log`, metrics `logs/lgbm_members_v4.csv`; seed 3 finished at 13:15): 63 leaves with linear trees **11.34** (seeds 11.45, 11.47, 11.37) against 11.65, +0.31, better in 3 of 4 quarters (9.49, 9.92, 14.76, 11.21 against 9.92, 10.44, 14.75, 11.50), DM p 0.001; with all three seeds no flag (extreme MAE 35.18 against 34.43, spikes hit 46 / 21 false alarms against 41 / 27). **It fails the threshold of 0.5: the point LightGBM of v4 keeps the settings of v3**, retrained every day with the window average.
      - **The probabilistic LightGBM** (same log): QRA on the daily point LightGBM **CRPS 9.09** (7.50, 8.01, 12.14, 8.69), well calibrated (6.2 % below the 5 % quantile, 6.3 % above the 95 % quantile), pinball loss 0.60 / 1.04 at 0.01 / 0.99. The asinh QRA 8.93 (7.56, 7.96, 11.39, 8.80), +0.16 but better in only 2 of 4 quarters (DM p 0.027, flag: 3 more false alarms): it fails the rule of B, with clearly better tails (pinball loss 0.49 / 0.68, a third lower at 0.99). The quantile LightGBM retrained monthly 9.53, −0.45 against the QRA and in no quarter better: it stays out. **The probabilistic LightGBM of v4 is the QRA on the price level**; the quantile LightGBM is dropped, the QRA is better and costs minutes instead of 23 models per refit.
      - **Decided by the user on 2026-12-23** (as proposed, by the precedent of C2): the asinh QRA on LightGBM goes to D as a candidate member for the tails, like the asinh QRA on LEAR; it fails the rule of B for the whole distribution, but D1 weights every quantile level on its own.
      - **For C5**: the QRA of the warm-up year needs the point LightGBM on the year before it, 28 March 2022 to 31 March 2023 (364 forecast days before April 2023); the quantile LightGBM computed for the warm-up year is no longer needed. **Started 2026-12-23 at 14:10** with the consent of the user, four processes of one quarter each, seeds 1 to 3 (`python scripts/model_variants.py --study lgbm_members_v4 --only lgbm --start 2022-03-28 --end 2022-07-01` and so on; `logs/lgbm_members_v4_warmup_q1.log` to `q4.log`). Before October 2022 the window of 1461 days reaches back before the first day of the data (October 2018) and takes the days there are, as LEAR does; there the window average has three different models instead of four. Then the QRA (level and asinh) on it for both years.
  - **Result of the screen, quantile variants** (2026-12-23, seed 1; 35 and 70 minutes next to the other runs of the night). On the price level: CRPS **9.53** (per quarter 8.45, 8.26, 12.42, 9.01), pinball loss 0.63 at the level 0.01 and 1.33 at 0.99; the median has the MAE 12.69 (the point LightGBM with seed 1: 12.68). On the asinh scale: CRPS 9.60 (−0.06), better only in the fourth quarter of 2024 (12.33 against 12.42), Diebold-Mariano on the daily CRPS p = 0.82; the upper tail is worse (pinball loss 1.51 against 1.33 at 0.99), the median hits 13 instead of 22 spikes, its extreme MAE is 1.4 higher (flag). So the asinh does not help the quantiles of LightGBM either, although a quantile transforms back without bias; a possible reason, not tested: on the asinh scale the high prices lie close together, so the trees split them less finely. **The price level stays** (proposed in the night, decided 2026-12-23).
    - **Calibration**: the quantiles of LightGBM are too narrow, 10.1 % of the prices lie below the 5 % quantile and 9.6 % above the 95 % quantile, instead of 5 % each (presumably because each LightGBM fits its quantile on the training days, where the trees fit closer than on new days). The combination (D1) and the recalibration of D3 have to widen them.
    - **Cost in the setting of B3**: one refit is 23 models. Monthly retraining takes about 35 minutes per seed and year, weekly about 4.4 times as many refits, daily 30 times; the window average costs about 3 times a single fit (B3: 10 against 3.5 seconds). With the setting of B3 the quantile LightGBM would take hours (weekly with the window average about 8 hours per seed and year) up to days (daily). **Decided 2026-12-23: monthly.** A finer interval costs about 8 hours per seed and year weekly and days daily, on the laptop only, and twice for C5. The quantile LightGBM contributes the centre of the distribution to D, while its tails are too narrow and come better from QRA (C2). To give the quantiles the centre of the daily point forecast anyway, **QRA on the daily point LightGBM** (level and asinh, as in C2) is added as a probabilistic variant: it costs minutes, as the point forecasts exist from April 2023 on. Being cheaper than the quantile LightGBM, it comes first in the order, and the quantile LightGBM has to beat it by the rule of B (`configs/lgbm_members_v4.toml`; decided once the combination above is computed).
- [x] **C2. LEAR v4**: as in the benchmark with the inputs and target of B (B2: the level, inputs and target normalized by median and MAD, `lear(..., transform="median")`, instead of the asinh of epftoolbox); recalibrated daily by construction; a probabilistic forecast by quantile regression on its forecasts, with and without the asinh; its gas coefficient over time as a byproduct for the notebooks.
  - **Prepared 2026-12-23 and started on the laptop in the night**, in the absence of the user, who had asked to go on alone as far as possible (logs `logs/lear_variants_v4_<variant>.log`, metrics `logs/lear_variants_v4.csv`, forecasts `logs/backtest/lear_variants_v4/`). C2 does not wait for B3: LEAR is recalibrated every day and averages its four windows by construction, so the weighting and the interval of B3 do not apply to it.
    - **Code**: `src/spotforecast/studies/variants.py` with `scripts/model_variants.py` (tests `tests/test_variants.py`), the runner of the variants of stage C, also for C1: every variant in the walk-forward over the validation year; a variant replaces the current choice only if it passes the rule of the study against it (the cheaper variant first, so it wins a tie); probabilistic variants are decided the same way by the CRPS; the spike criterion is flagged. The days of a walk-forward are independent, so one variant can be computed beforehand in another process (`--only`); LEAR uses one core, so the two variants run in parallel, with a lower priority than B3.
    - **Variants** (`configs/lear_variants_v4.toml`, inputs `configs/lear_c2.toml`): (1) the reference, LEAR with the inputs of B1, the price level of B2 (`transform = "median"`), recalibrated every day; (2) plus the gas and CO₂ price as two inputs of every hour, their last value known at 12:00 on D-1 (`last_values` in `lear.py`; the benchmark has no fuel prices), decided by the rule of an input group (0.1 €/MWh, 3 of 4 quarters); (3) and (4) **QRA** on the chosen LEAR (`src/spotforecast/models/qra.py`): for every hour $h$ and level $\tau$, $q_\tau(D,h) = a_{\tau,h} + b_{\tau,h}\,\hat y_{D,h}$ with $a, b$ minimizing the pinball loss on the last 364 days, re-estimated every day; once on the price level, once after the asinh of the prices normalized by median and MAD of the window, transformed back (a quantile is equivariant under an increasing map, so no bias as in B2; the transformed quantiles stay within one unit beyond the transformed prices of the window, about 2,300 €/MWh for a window up to 900). For the window the chosen LEAR also runs on the year before the validation year. QRA is decided by the CRPS.
    - **QRA in seconds instead of an hour and a half**: for a fixed slope $b$ the best intercept is the $\tau$-quantile of $y - b x$, and the remaining loss is convex in $b$; a golden-section search over $b$ for all levels at once gives the optimum of the linear program (test: never worse than HiGHS, 1e-12 in a check of 20 data sets), 4 minutes per year of daily re-estimation instead of 90.
    - **The quantile levels of all members** (`QUANTILES` in `backtest.py`, also the default of NBEATSx): every 5 % from 0.05 to 0.95 and 0.01, 0.025, 0.975, 0.99, because about 1 % of the hours lie above 250 €/MWh and D3 needs the tails; 23 levels. The CRPS on this grid weights every level by the share of $[0,1]$ it stands for (from the midpoint to its lower neighbour to the midpoint to its upper one), $\text{CRPS} \approx 2\sum_k w_k\,\overline{L_{\tau_k}}$; for a point forecast it is the absolute error. Reported for quantile forecasts as well: the share of prices below $q_{0.05}$ and $q_{0.95}$ (calibration).
    - **Checks**: the base variant gives exactly the forecasts of `lear_b1` (the fuel prices are only used when named); a smoke run of the whole chain on three days; one recalibration takes 15 seconds on one core next to B3, so about 1.5 to 2 hours per variant.
  - **Result, point** (2026-12-23; each variant 2 hours on one core next to B3 and C1, `logs/lear_variants_v4_lear.log`, `logs/lear_variants_v4_lear_fuel.log`). LEAR recalibrated every day: MAE **14.20** (recalibrated every month in B2: 14.66), per quarter 12.11, 12.39, 18.54, 13.79; RMSE 29.31, bias −1.52, extreme MAE 43.0, spikes hit 16 of 94 with 26 false alarms, negative hours hit 273 with 37 false alarms. With the gas and CO₂ price: MAE **14.07** (−0.13), better in 4 of 4 quarters (11.99, 12.25, 18.42, 13.63), DM p < 0.001; extreme MAE 43.1 (+0.17), spikes hit 16 with 23 false alarms, negative hours 274 with 37: no flag of the spike criterion. It passes the rule of an input group, so **QRA is built on `lear_fuel`** (proposed in the night, decided 2026-12-23).
  - For the window of QRA, `lear_fuel` was run on 27 March 2023 to 31 March 2024 in four processes of one quarter each (`--only lear_fuel --start ... --end ...`, logs `logs/lear_variants_v4_ext1.log` to `ext4.log`; 35 minutes, 369 days, the two clock-change days excluded); the study then took all days from the cache.
  - **Result, QRA** (2026-12-23; `logs/lear_variants_v4.log`, metrics `logs/lear_variants_v4.csv`, quantiles `logs/backtest/lear_variants_v4/qra_of_lear_fuel.csv` and `qra_asinh_of_lear_fuel.csv`; 3.5 and 4.5 minutes for the year). The decision was taken again from the cache (`logs/lear_variants_v4_rerun.log`, likewise `logs/lgbm_variants_v4_rerun.log` for C1) after the Diebold-Mariano test of probabilistic variants had been switched from their medians to the daily CRPS (`crps_hourly` and `diebold_mariano_losses` in `backtest.py`); the forecasts did not change.

    | QRA on `lear_fuel` | CRPS | CRPS per quarter | Pinball 0.01 / 0.99 | Below $q_{0.05}$ / above $q_{0.95}$ | Mean width of the 90 % interval | Hours above 250 €/MWh above $q_{0.95}$ | Median: MAE, extreme MAE |
    |---|---|---|---|---|---|---|---|
    | price level | 10.58 | 8.70, 8.94, 14.74, 9.96 | 0.73 / 1.28 | 5.8 % / 6.7 % | 55 €/MWh | 77 % | 14.03, 45.3 |
    | asinh | 10.52 | 8.86, 9.00, 13.99, 10.23 | 0.55 / 0.99 | 5.6 % / 6.3 % | 61 €/MWh | 51 % | 14.11, 45.4 |

    - Both are well calibrated, unlike the quantiles of LightGBM in C1 (10.1 % / 9.6 %, width 40 €/MWh, 84 % of the hours above 250 €/MWh above $q_{0.95}$), which have the lower CRPS through their better centre. This is the case of CRPS learning (D1): the centre from one member, the tails from another.
    - The asinh lowers the CRPS by 0.07, better only in the fourth quarter of 2024 (13.99 against 14.74, the quarter of the Dunkelflaute spikes), DM p 0.25 on the daily CRPS: it fails the rule of B, so **the QRA on the price level stays** (proposed in the night, decided 2026-12-23). Its outer quantiles are clearly better, though (pinball loss −25 % at 0.01 and at 0.99), and in the hours above 250 €/MWh only 51 % instead of 77 % of the prices lie above its 95 % quantile: a line on the asinh scale is convex on the price level, so the upper quantiles grow faster than linearly with the forecast. **Decided by the user on 2026-12-23: the asinh QRA goes to D as a candidate member for the tails**; the rule of B judges the whole distribution, while D1 weights every quantile level on its own.
    - Not done in C2: the gas coefficient of LEAR over time (a byproduct for the notebooks; the walk-forward does not keep the models, so it needs its own run). It is no part of the model, and LEAR is not in v4 (D4), so it moved to E4 (2026-12-26); C2 is closed.
- [x] **C3. NBEATSx v4**, first on the fixed split (trained until March 2024, no early stopping on the validation year):
  - (a) a small architecture search around the choices of the paper;
  - (b) output and loss (table "Losses"): absolute error, several quantiles, Johnson SU, CRPS; the median is the point forecast, so the MAE stays comparable with v3;
  - (c) the anchor variant (the level of the last day subtracted and added back);
  - (d) the ensemble from different configurations (training windows, early-stopping sets) instead of seeds alone;
  - (e) optional: training on Germany with AT, NL, BE and FR, if A2 delivered their data;
  - (f) the shared choices of B checked once more for the network: the target transformation of B2 and the weights of B3 against none, 3 seeds on the fixed split (one fit 10 seconds on the GPU); B decides them with LightGBM, and a network with its own normalization and early stopping may react differently. The NBEATSx always gets the calendar of day D next to the inputs of B (A6: without it 16.0 instead of 12.0 on April 2024);
  - finalists with three seeds.
  - **Prepared 2026-12-23** for Colab (GPU): `configs/nbeatsx_c3.toml` (the inputs of B1 and the calendar of day D) and `configs/nbeatsx_variants_v4.toml` (the study), run by `scripts/model_variants.py`. The runner of stage C now also takes NBEATSx variants (`model = "nbeatsx"`, the settings in `nbeatsx = {...}`), the fixed split (`interval = "none"`: one fit on the days until March 2024, then the forecasts of the whole validation year) and a **screen** (`screen = true`): every variant changes one thing and is judged against the reference, not against the variant chosen before, because the one-change variants do not build on each other. The variants that pass are combined in a second round; only that combination is confirmed and goes to C4. New in `nbeatsx.py`: the anchor (c); random early-stopping days (d); the CRPS as the loss of the quantile output (b), the pinball loss of each level weighted by the share of $[0,1]$ it stands for (the plain mean of the 23 levels overweights the tails, which have more levels per unit of probability).
    - **Variants**, 3 seeds each. Point outputs, by the MAE and the rule of a model change: the reference (A6: the absolute error, one block per stack, 2 layers of 512 units, a backcast of 168 hours, learning rate 1e-3, the last 56 training days for early stopping); the squared error; Huber; the anchor; 3 blocks per stack; 256 and 1,024 units; dropout 0.1; learning rate 3e-4; 56 random early-stopping days. By the rule of B (f): the asinh after median and MAD, and the window average of B3 (also the ensemble over training windows of (d)). Probabilistic outputs, by the CRPS and the rule of a model change: the 23 quantiles with the mean pinball loss (reference), the same with the CRPS loss, and the Johnson SU distribution.
    - **Not in the screen**: (e), the training on several markets, needs the data of four more zones (open decision 3); an ensemble over early-stopping sets beyond the window average is left to the combination of D.
    - **Checks**: tests (no variant uses the price of day D; the anchor is the mean of day D-1 in normalized prices and is added back; the CRPS loss equals the weighted pinball loss; the screen judges against the reference; the settings of model config and variant are merged; the fixed split is one period); a run of the whole chain on the laptop CPU with 30 training steps (a test of the code, no result).
  - **Result of the screen** (2026-12-23, Colab T4, run by the user; output in `logs/nbeatsx_variants_v4_colab_output.txt`, the CSV on Drive). For comparison, LightGBM with the inputs of B1 and the settings of v3 on the same fixed split: MAE **13.30** (seeds 13.35, 13.45, 13.51; per quarter 12.06, 12.25, 16.71, 12.17; bias −0.97).

    | Variant | MAE | Seeds 1, 2, 3 | Per quarter | Bias | Extreme MAE | Spikes hit / false alarms | Against the reference |
    |---|---|---|---|---|---|---|---|
    | point (reference) | 15.88 | 16.70, 17.73, 18.14 | 11.40, 13.55, 21.70, 16.90 | −2.1 | 51.3 | 7 / 19 | |
    | squared error | 19.59 | 19.11, 19.84, 24.45 | 17.37, 21.98, 22.93, 15.97 | +7.3 | 58.1 | 7 / 20 | −3.71 |
    | Huber | 23.46 | 25.84, 24.17, 22.44 | 25.24, 30.43, 21.23, 16.70 | +10.3 | 80.4 | 9 / 15 | −7.58 |
    | anchor | 19.46 | 22.83, 20.50, 19.16 | 18.69, 21.73, 21.82, 15.47 | +3.5 | 62.0 | 23 / 37 | −3.58 |
    | 3 blocks per stack | 18.14 | 20.05, 23.05, 19.51 | 15.31, 18.46, 22.03, 16.72 | +2.0 | 58.8 | 4 / 13 | −2.26 |
    | 256 units | 19.39 | 19.37, 19.32, 23.02 | 17.35, 20.39, 22.35, 17.42 | +1.4 | 66.9 | 4 / 15 | −3.51 |
    | 1,024 units | 16.75 | 18.73, 16.34, 19.89 | 12.85, 15.57, 21.89, 16.69 | +1.1 | 54.1 | 8 / 17 | −0.87 |
    | dropout 0.1 | 18.93 | 15.57, 22.02, 22.15 | 16.42, 19.35, 21.81, 18.10 | +1.3 | 68.4 | 4 / 11 | −3.05 |
    | learning rate 3e-4 | 17.82 | 19.80, 17.24, 21.21 | 15.91, 17.41, 21.83, 16.09 | +5.0 | 53.5 | 14 / 16 | −1.94 |
    | random early-stopping days | 18.14 | 18.25, 18.93, 22.48 | 14.44, 16.49, 22.83, 18.84 | −1.9 | 54.7 | 7 / 15 | −2.27 |
    | asinh (rule of B) | 16.02 | 16.68, 16.64, 17.07 | 13.98, 16.49, 18.70, 14.89 | −1.6 | 58.3 | 4 / 1 | −0.15, 2 quarters better |
    | window average (rule of B) | 16.59 | 16.52, 20.22, 15.64 | 12.52, 15.70, 20.90, 17.24 | −1.1 | 53.7 | 4 / 9 | −0.71 |

    | Probabilistic | CRPS | Per quarter | Median: MAE, bias | Pinball 0.01 / 0.99 | Below $q_{0.05}$ / above $q_{0.95}$ | Against the reference |
    |---|---|---|---|---|---|---|
    | quantiles, mean pinball (reference) | 16.11 | 14.25, 19.35, 18.68, 12.03 | 20.85, +9.9 | 1.52 / 2.20 | 24.6 % / 7.3 % | |
    | quantiles, CRPS loss | 16.55 | 15.72, 19.54, 18.08, 12.75 | 21.23, +7.2 | 1.73 / 2.16 | 20.1 % / 7.7 % | −0.44 |
    | Johnson SU | 15.33 | 12.87, 16.08, 17.65, 14.70 | 18.52, +0.9 | 3.21 / 3.69 | 27.1 % / 21.5 % | +0.78, 3 quarters, DM p 0.005, flag: extreme MAE +3.7 |

    - **By the rule**: no point variant passes, the reference stays; of the probabilistic outputs the Johnson SU distribution passes (+0.78 CRPS in 3 of 4 quarters), with the flag of the spike criterion.
    - **The network is unstable**: the single seeds of the reference lie 1.4 €/MWh apart (LightGBM: 0.16), and their mean (15.88) is 0.8 to 2.3 better than each of them. With this noise three seeds cannot show a difference of 0.5, and the rule "every seed better" is out of reach for almost any variant (dropout has the best single seed, 15.57, and the two worst ones).
    - **The fixed split measures mainly the drift**: right after the training NBEATSx is better than LightGBM (second quarter of 2024: 11.40 against 12.06), but it falls behind with every quarter without retraining (13.55 against 12.25, 21.70 against 16.71, 16.90 against 12.17). The screen therefore ranks the variants largely by how they survive a year without retraining, which does not matter when the model is retrained every month or week (C4). The asinh, for example, is worse in the first two quarters and much better in the last two (18.70 against 21.70 in the Dunkelflaute quarter).
    - **The quantiles are badly calibrated**: 24.6 % of the prices lie below the 5 % quantile, the median is 9.9 €/MWh too high, and already in the first quarter the CRPS (14.25) is above the MAE of the point output (11.40), so it is not only the drift. The Johnson SU distribution has the better centre but much worse tails (pinball loss at 0.01 and 0.99 twice as high, 21.5 % of the prices above its 95 % quantile, 4 instead of 10 spikes hit).
    - **The cause, found the same day: a defect of the input scaling of NBEATSx (A6).** The covariates were normalized by median and MAD like the price. The solar forecast of Austria is zero half of the time, so its MAD is small (median 18, scale 26.7 MW) and its peaks reached 98.7 units (99th percentile 48.7; every other input stays below 6). Through the exogenous block and the doubly residual chain, the untrained network passed residuals of about 14 instead of 0.8 to the next block. The trend basis added to this: in days, its square reaches 49 at the start of a backcast of a week. This fits the observations: the asinh variant, which also put the covariates through the asinh, had the narrowest seeds (16.68, 16.64, 17.07). LightGBM is not affected (trees do not depend on the scale); LEAR normalizes its inputs by median and MAD as well, but as a linear model it only changes the effective penalty of that input (not examined further).
    - **Correction** (`nbeatsx.py`): the covariates go through the asinh after median and MAD (`covariate_scaling = "asinh"`; the price keeps the level of B2 unless a variant asks for the asinh), and the trend is counted in backcast lengths, so its powers stay within $[-1, 1]$ (`trend_time = "backcast"`). In the untrained network every block then outputs 0.1 to 0.5 units and the residual stays at the size of the prices (0.8). The old setting stays available (`configs/nbeatsx_c3_first.toml`, to which `configs/nbeatsx_variants_v4.toml`, the record of the first screen, now points; checked: it gives the forecasts of the old code to the last digit).
    - **Consequence**: the first screen decides nothing. It is repeated with the correction as `configs/nbeatsx_screen_v4.toml` (the same variants, a new name, so that the cached forecasts of the first screen are not taken), followed by a diagnosis on Colab (the best step of every fit, ten instead of three seeds, training without early stopping, monthly retraining, the calibration of the quantiles per quarter). Of the probabilistic outputs the quantiles would have stayed by the precedent of B2 even though the Johnson SU distribution passed, because its tails were clearly worse; this is judged again on the corrected screen.
    - **Diagnosis of the corrected reference** (2026-12-23, Colab T4, `scripts/diagnose_nbeatsx.py`, output in `logs/diagnose_nbeatsx_colab_output.txt`), MAE on the validation year:

      | Run | Single seeds | Mean of the seeds | Per quarter (mean) |
      |---|---|---|---|
      | point, fixed split, early stopping (seeds 1 to 3) | 16.44, 16.43, 17.29 | 16.04 | 13.7, 15.2, 20.5, 14.7 |
      | the same with seeds 1 to 10 | 15.76 to 17.29, average 16.41 | 15.42 | 12.9, 14.5, 20.0, 14.3 |
      | point, fixed split, without early stopping (3,000 steps) | 16.04, 16.39, 16.61 | 15.57 | 13.1, 14.6, 20.3, 14.3 |
      | quantiles, fixed split (median) | 15.78, 16.43, 16.48 | 15.71 | 13.0, 14.9, 20.4, 14.5 |
      | point, retrained every month | 15.43, 15.87, 16.10 | 15.04 | 12.9, 13.2, 20.7, 13.4 |
      | for comparison: LightGBM, retrained every month | 12.68, 12.86, 12.74 | 12.59 | 11.2, 11.1, 15.3, 12.8 |

      1. **The correction** made the single seeds better (16.72 against 17.52 on average for seeds 1 to 3) and the bias small, but their mean is not better (16.04 against 15.88): the seeds of the first screen erred in more different directions, so their mean gained more. Its main effect is on the quantiles: the median went from 20.85 to 15.71, its bias from +9.9 to −0.7.
      2. **Early stopping stops too early.** The best step lies between 300 and 1,300 for the point output and at 200 to 300 for the quantiles, before or around the first halving of the learning rate (step 750). Training the full 3,000 steps is better with every seed (16.04, 16.39, 16.61 against 16.44, 16.43, 17.29 with the same seeds) and with their mean (15.57 against 16.04). The last 56 training days are presumably too few and too unlike the year after them to judge the training.
      3. **Seeds**: the mean of 3 seeds is 0.7 better than their average single seed, the mean of 10 seeds about 1.0 (LightGBM: 0.05). More seeds make NBEATSx better and its comparisons more reliable; a fit costs 10 to 20 seconds on the GPU.
      4. **Monthly retraining** gains 1.0 against the fixed split (15.04), above all in the third quarter of 2024 and the first of 2025. It does not help in the Dunkelflaute quarter (20.7; LightGBM 15.3, LEAR 18.4): the gap of NBEATSx to LightGBM (2.45 with monthly retraining) lies mostly there.
      5. **The quantiles are too narrow**: 8 to 22 % of the prices lie below the 5 % quantile and 8 to 27 % above the 95 % quantile, already in the first quarter; their early stopping at step 200 to 300 is presumably part of it.
      6. **A question of the rule for the user**: `every seed` compares each seed of a variant with the MAE of the mean forecast of the reference. For LightGBM the two hardly differ (0.05), for NBEATSx the mean of 3 seeds is 0.7 better than a single seed, so a variant's seed would have to be 0.7 better only to count as better. Proposal: compare like with like, each seed of the variant with the average single seed of the reference (for the training without early stopping: 16.04, 16.39, 16.61 against 16.72). No earlier decision changes with it (LightGBM; and no variant of C1 reached 0.5). **Decided by the user on 2026-12-23**, together with 5 seeds for the second round; `variants.py` compares like with like since then.
  - **Result of the corrected screen** (2026-12-23, Colab T4, `configs/nbeatsx_screen_v4.toml`, output in `logs/nbeatsx_screen_v4_colab_output.txt`), against the reference (MAE 16.04; seeds 16.44, 16.43, 17.29, their average 16.72):

    | Variant | MAE | Seeds | Per quarter | Gain | Better quarters | DM p | Flag | With every seed like with like |
    |---|---|---|---|---|---|---|---|---|
    | squared error | 15.55 | 16.54, 16.70, 16.56 | 12.77, 13.79, 21.01, 14.61 | +0.49 | 3 | 0.002 | false alarms +6 | fails (0.49) |
    | Huber | 15.89 | 16.69, 17.09, 16.04 | 13.69, 13.94, 21.11, 14.83 | +0.15 | 1 | 0.17 | false alarms +28 | fails |
    | anchor | 16.23 | 16.74, 17.00, 16.85 | 13.21, 14.85, 21.97, 14.88 | −0.19 | 2 | 0.67 | false alarms +119 | fails |
    | 3 blocks per stack | 15.66 | 17.24, 15.95, 16.19 | 13.41, 15.06, 19.95, 14.18 | +0.38 | 4 | 0.005 | false alarms +14 | fails |
    | 256 units | 15.77 | 16.13, 18.03, 16.04 | 12.78, 14.60, 20.71, 14.99 | +0.27 | 2 | 0.017 | | fails |
    | 1,024 units | 15.94 | 16.10, 17.62, 16.64 | 13.53, 14.92, 20.88, 14.43 | +0.10 | 3 | 0.22 | | fails |
    | dropout 0.1 | 15.60 | 16.53, 16.04, 17.25 | 12.86, 14.30, 20.75, 14.48 | +0.44 | 3 | 0.001 | | fails |
    | learning rate 3e-4 | 15.48 | 15.73, 15.87, 16.21 | 12.57, 14.38, 20.48, 14.48 | +0.56 | 4 | < 0.001 | false alarms +6 | **passes** |
    | random early-stopping days | 15.29 | 16.34, 15.94, 15.52 | 12.51, 13.96, 20.66, 14.02 | +0.75 | 3 | < 0.001 | false alarms +10 | **passes** |
    | asinh of the price (rule of B) | 16.14 | 16.73, 16.90, 17.11 | 13.79, 16.93, 19.19, 14.62 | −0.10 | 2 | 0.60 | extreme MAE +7.7 | fails |
    | window average (rule of B) | 15.11 | 15.23, 15.29, 15.26 | 12.16, 14.03, 19.81, 14.41 | +0.94 | 4 | < 0.001 | | **passes** |

    Probabilistic, against the quantiles with the mean pinball loss (CRPS 12.18, per quarter 9.68, 11.24, 16.64, 11.17; median 15.71; 13.9 % below $q_{0.05}$, 14.1 % above $q_{0.95}$): the CRPS loss 12.25 (−0.06), the Johnson SU distribution 12.19 (−0.00, flags extreme MAE +1.6 and false alarms +12). **The quantiles stay**; the question of the Johnson SU distribution from the first screen is settled.
    - **Passed**, with the rule of every seed like with like (with the old rule only the window average): the window average, the learning rate 3e-4 and the random early-stopping days. The flags of the two last ones are more false alarms (+6 and +10, mostly negative hours), with a lower extreme MAE (47.3 and 46.8 against 48.6), so by the precedent of B1 (`margin`) they do not keep them out. All three act on the same weakness that the diagnosis showed, the early stop on the last 56 days: a lower learning rate stops later, other early-stopping days judge better, and the window average adds models.
    - **The window average is also a larger ensemble**: with 3 seeds it averages 12 networks. The mean of 10 seeds of the reference reached 15.42 (diagnosis), the window average with 12 networks 15.11; so roughly two thirds of its gain may come from the number of networks and one third from the windows. It costs four fits per seed, which matters for the walk-forward of C4.
    - The asinh of the price is worse with the corrected scaling (it is better only in the Dunkelflaute quarter, 19.19 against 20.50) and has the flag of the extreme MAE: the price level of B2 stays for NBEATSx too. The anchor raises 113 more false alarms below 0 €/MWh.
    - With 15.11 the best variant is still 1.8 behind LightGBM on the same split (13.30).
  - **Second round** (`configs/nbeatsx_round2_v4.toml`, 5 seeds, each step against the choice before it): the reference; the window average (rule of B); the window average with the learning rate 3e-4 and the random early-stopping days (rule of a model change, every seed like with like); for the probabilistic output the quantiles, and the quantiles with the same training. Then C4 with the result.
  - **Result of the second round** (2026-12-23, Colab T4, output in `logs/nbeatsx_round2_v4_colab_output.txt`), 5 seeds:

    | Variant | MAE (median) | Seeds | Per quarter | CRPS | Below $q_{0.05}$ / above $q_{0.95}$ | Spikes hit / false alarms | Negative hours hit / false alarms | Extreme MAE | Against the choice before |
    |---|---|---|---|---|---|---|---|---|---|
    | point (reference) | 15.79 | 16.44, 16.43, 17.29, 16.21, 17.20 | 13.42, 14.87, 20.21, 14.63 | | | 19 / 19 | 213 / 34 | 48.1 | |
    | point, window average | 14.98 | 15.23, 15.29, 15.26, 15.06, 15.07 | 11.95, 13.79, 19.63, 14.56 | | | 7 / 11 | 253 / 32 | 49.1 | +0.81, 4 quarters, **passes** (rule of B) |
    | point, window average, learning rate 3e-4, random early-stopping days | 14.75 | 14.95, 15.01, 14.97, 14.88, 14.93 | 11.62, 13.39, 19.31, 14.69 | | | 10 / 11 | 270 / 39 | 46.8 | +0.23, 3 quarters, fails (0.5) |
    | quantiles (reference) | 15.59 | 15.78, 16.43, 16.48, 15.89, 16.53 | | 12.22 | 16.1 % / 14.9 % | 19 / 20 | 209 / 26 | 48.6 | |
    | quantiles, window average, learning rate 3e-4, random early-stopping days | **14.60** | 14.63, 14.87, 14.77, 14.84, 14.72 | | **11.18** (8.40, 9.61, 15.80, 10.91) | 8.9 % / 14.4 % | 10 / 11 | 278 / 54 | 47.4 | +1.04, 4 quarters, **passes**; flag: false alarms +19 |

    - The three changes overlap, as expected from the diagnosis: on top of the window average the lower learning rate and the random early-stopping days add only 0.23 for the point output. For the quantiles, whose early stopping chose step 200 to 300, the same training gains 1.04 in CRPS, and the tails become much better (pinball loss 0.68 against 1.18 at the level 0.01, 2.07 against 2.27 at 0.99; 8.9 % instead of 16.1 % below the 5 % quantile; the upper tail is still too narrow).
    - The flag of the quantiles: 28 more false alarms below 0 €/MWh, but 69 more negative hours hit, 9 fewer false alarms above 250 €/MWh, and a lower extreme MAE (47.4 against 48.6); by the precedent of B1 it does not keep them out.
    - **The window average smooths the spikes of the point forecast**: it hits 7 instead of 19 of the 94 hours above 250 €/MWh, with 11 instead of 19 false alarms, at an extreme MAE 0.9 higher (below the flag of 1). Averaging four networks pulls single high forecasts down.
    - **Decided by the user on 2026-12-23** (as proposed): **NBEATSx v4 is the quantile output with the window average, the learning rate 3e-4 and 56 random early-stopping days, and its median is its point forecast** (as planned in C3 b). Reasons: (1) the median is a better point forecast than the chosen point output (14.60 against 14.98, with every seed better: 14.63 to 14.87 against 15.06 to 15.29), though not by the 0.5 of a model change; (2) at equal accuracy the cheaper setting wins, and one network for point and quantiles halves the GPU time of C4 and C5 against two; (3) it hits more spikes than the point output with the window average (10 against 7) and its quantiles carry the tails that D needs. The spikes are meant to come from LightGBM (41 of 94 hit) and from the upper quantiles in the combination of D, not from the median of NBEATSx.
- [x] **C4. NBEATSx interval** in the walk-forward: a full refit every month against every week (3 seeds over two years: about 1.5 against 7 GPU hours); daily only as a warm start (continuing the training of the day before for a few hundred steps), and only if B3 showed daily clearly better than weekly.
  - **Prepared 2026-12-23** (`configs/nbeatsx_interval_v4.toml`), with the proposal of C3: the quantile output with the window average, the learning rate 3e-4 and the random early-stopping days, monthly (12 refits) against weekly (53 refits) over the validation year, 3 seeds (with the window average the seeds lie close together), the cheaper first, by the rule of B on the CRPS as in B3. Daily refits stay out: B3 found daily only 0.12 better than weekly for LightGBM, not clearly better, and the window average fits four networks per refit (about 145 against 635 fits, about 45 minutes against 3 hours on a T4). A warm start does not combine with the window average (several models per refit). The interval chosen is then run on the warm-up year April 2023 to March 2024 for C5. With the decision of C3 the configuration stands as prepared; waiting for the Colab run (cell below).
  - **Result** (2026-12-24/25 on a T4, `logs/nbeatsx_interval_v4_colab_output.txt`, 20 minutes monthly, 90 minutes weekly):

    | Interval | CRPS | median MAE (seeds) | CRPS per quarter | extreme MAE | spikes hit / false alarms | negative hit / false alarms | below q0.05 / q0.95 | pinball 0.01 / 0.99 |
    |---|---|---|---|---|---|---|---|---|
    | month | 10.44 | 13.67 (13.75, 13.76, 13.80) | 8.03, 8.70, 15.70, 9.35 | 45.35 | 12 / 13 | 303 / 56 | 9.4 % / 86.5 % | 0.63 / 1.83 |
    | week | **10.18** | **13.38** (13.42, 13.54, 13.54) | 7.61, 8.51, 15.26, 9.36 | 43.89 | 12 / 16 | 302 / 59 | 9.5 % / 88.2 % | 0.59 / 1.76 |

    Weekly passes the rule of B: +0.26 CRPS, better in 3 of 4 quarters (the first quarter of 2025 by 0.01 worse), DM p below 0.001; flag: 6 more false alarms (3 spikes, 3 negative).
  - **Decided by the user on 2026-12-25** (as proposed): **NBEATSx is retrained every week.** Reasons: (1) it passes the rule; (2) the flag is the case of B1 and B3: more false alarms at an extreme MAE that does not rise (here 1.5 lower) and the same spikes hit; (3) the cost is small: 90 minutes per year with 3 seeds on a T4, live one refit a week of about 100 seconds on the GPU or about 14 minutes on the laptop (12 fits of about 70 seconds).
  - Observations for D, not decisions:
    - **The retraining is what NBEATSx lacked on the fixed split**: the median falls from 14.60 (round 2 of C3) to 13.38. It stays 1.7 behind LightGBM (11.65) and 0.7 ahead of LEAR (14.07); like every model its worst quarter is the fourth of 2024 (the week from 4 November, the dark doldrums: MAE 40 to 42).
    - **Its quantiles are too narrow**: 9.5 % of the prices lie below the 5 % quantile and 11.8 % above the 95 % quantile, so the central 90 % interval holds only 79 %; the pinball loss at 0.99 is 1.76 (the QRA members of C1 and C2: 0.68 to 1.28). **Decided by the user on 2026-12-25** (as proposed): as in C1, the QRA on the median of the weekly NBEATSx (level, then asinh) against the quantiles of the network by the rule of B (`configs/nbeatsx_interval_v4.toml`, variants `qra` and `qra_asinh`; minutes on Colab once the warm-up year is computed).
  - **Result of the QRA** (2026-12-25, Colab T4, run by the user; output in `logs/nbeatsx_interval_v4_qra_colab_output.txt`), each against the quantiles of the network on the validation year:

    | | CRPS | CRPS per quarter | pinball 0.01 / 0.99 | below q0.05 / above q0.95 | gain, quarters better, DM p |
    |---|---|---|---|---|---|
    | quantiles of the network (week) | **10.184** | 7.61, 8.51, 15.26, 9.36 | 0.59 / 1.76 | 9.5 % / 11.8 % | |
    | QRA on the price level | 10.339 | 7.79, 8.62, 15.61, 9.34 | 0.64 / 1.45 | 5.1 % / 6.7 % | −0.16, 1, 0.99 |
    | asinh QRA | 10.098 | 7.88, 8.53, **14.57**, 9.42 | **0.50 / 0.96** | 5.6 % / 6.4 % | +0.09, 1, 0.23 |

    - **By the rule (decided in C4), the quantiles of the network stay** the probabilistic NBEATSx; both QRA fail it, and the median of the network stays its point forecast (MAE 13.38 against 13.58 and 13.61 for the medians of the QRA). The asinh QRA misses the 0.1 narrowly and is better only in the fourth quarter of 2024 (14.57 against 15.26, the quarter of the Dunkelflaute spikes). This is the same pattern as in C1 and C2: the network is sharper in the centre, while the asinh QRA is calibrated and much better at the outer levels (pinball loss −46 % at 0.99, −14 % at 0.01).
    - **By the precedent of C1 and C2 (proposed, decided by the user on 2026-12-25): the asinh QRA on NBEATSx goes to D as a candidate member for the tails.** The rule of B judges the whole distribution, while CRPS learning in D1 weights every level on its own. The QRA on the price level is dropped: it is worse than the network overall, and worse than the asinh QRA at both outer levels.
- [x] **C5. Member forecasts** of every finalist in the walk-forward from April 2023 to March 2025, point and quantiles: the first year warms up the combination weights, the second evaluates them; the LSTM of v3 as a reference.
  - **Started 2026-12-23 in the night for LightGBM and LEAR**, in the absence of the user, with the proposals of B3, C1 and C2 (computing only, no decision: if the user decides otherwise, only the computing time is lost). `configs/lgbm_members_v4.toml`: the point LightGBM retrained every day with the window average (seeds 1 to 3) and the quantile LightGBM retrained every month (seed 1). Their validation year is the same computation as in B3 and in the screen of C1 (checked: the same forecasts to the last digit on two days of two seeds and one month of the quantiles), so those forecasts were copied and only April 2023 to March 2024 is computed (`logs/lgbm_members_v4_q1.log` to `q4.log`, `logs/lgbm_members_v4_quantiles.log`). LEAR with the fuel prices has its forecasts from 27 March 2023 on already (C2); for the QRA of the first year it also runs on 21 March 2022 to 26 March 2023 (`logs/lear_variants_v4_ext2022_1.log` to `4.log`), where its window of 1456 days is cut to the days since October 2018 (LEAR takes the days there are).
  - **Done 2026-12-23 at 08:30**, without errors: the point LightGBM has 727 days per seed (April 2023 to March 2025; missing are only the four days of the clock change, as everywhere), the quantile LightGBM 24 months, LEAR with the fuel prices 1100 days from 21 March 2022. Nine processes ran in parallel: 2 hours 43 minutes per quarter of the point LightGBM (three seeds), 70 minutes for the quantiles, 28 to 40 minutes per quarter of LEAR. The QRA (level) on LEAR with the fuel prices is computed for both years at once (`logs/backtest/lear_variants_v4/qra_of_lear_fuel_from_2023-04-01.csv`, 4 minutes); on the validation year it is the same as the QRA of C2 (difference below 10⁻¹²). An observation for D, not a decision: the median of the QRA is a worse point forecast than LEAR itself in the first year (MAE 12.22 against 11.42), in the validation year about the same (14.03 against 14.07); the point forecast of the combination should therefore come from the point members, not from the median of the QRA. The asinh QRA on LEAR with the fuel prices, which the user took as a member for the tails, is computed the same way (`qra_asinh_of_lear_fuel_from_2023-04-01.csv`, 7 minutes; on the validation year the same as in C2). Still missing for C5: NBEATSx (C3/C4 on the GPU), and for LightGBM the decision of `lgbm_members_v4` (C1).
  - **LightGBM done 2026-12-23 at 17:02** (decision of C1): the point LightGBM on 28 March 2022 to 31 March 2023 (four processes, 134 to 158 minutes, 1101 forecasts, no errors; `logs/lgbm_members_v4_warmup_q1.log` to `q4.log`), then the QRA (level and asinh) on it for both years (`logs/backtest/lgbm_members_v4/qra_of_lgbm_from_2023-04-01.csv` and `qra_asinh_of_lgbm_from_2023-04-01.csv`, 6 minutes each, `logs/lgbm_members_v4_qra_warmup.log`); on the validation year both are the same as in C1 (difference below 10⁻¹²). In the warm-up year the point LightGBM has the MAE 10.10, the median of its QRA 9.88, the CRPS 7.57 (level) and 7.52 (asinh). An observation for D, not a decision: in the warm-up year all four QRA members are too wide (LightGBM level: 2.1 % below the 5 % quantile and 4.0 % above the 95 % quantile, LEAR level 1.4 % and 3.7 %), because their first 364 days of errors lie in the energy crisis of 2022; in the validation year they are calibrated. The weights learnt in the warm-up year see members that are too wide at first.
  - **For LightGBM and LEAR C5 is complete** (point and four QRA members, 727 days each from 1 April 2023); missing is NBEATSx (after C4) and the LSTM of v3 as a reference. NBEATSx followed on 2026-12-25 (below).
  - **NBEATSx prepared 2026-12-25** (with the proposal of C4, weekly): the warm-up year from Monday 27 March 2023 to the validation year, and the year before it from Monday 28 March 2022 for the QRA of the warm-up year (as for LightGBM and LEAR), each about 90 minutes on a T4 (Colab cells below). Both start on a Monday so that the weeks are those of C4 (a week starts on Monday; a walk-forward from Saturday 1 April 2023 would have a short first week and other refits than the cache). The combination takes NBEATSx from the cache with `start = "2023-03-27"` and cuts the days before 1 April 2023 off; for that the folder `logs/backtest/nbeatsx_interval_v4/` is copied from Drive to the laptop.
  - **NBEATSx done 2026-12-25**:
    - On Colab: the warm-up year from 27 March 2023 (the QRA of the validation year in C4 needed it) and the year from 28 March 2022. The second year is needed because the asinh QRA goes to D as a candidate member, and its first 364 days of errors lie before the warm-up year.
    - The folder was copied to the laptop and is complete: 158 weeks for each of the three seeds. The cache was checked first, because a missing week would have been trained on the CPU.
    - On the laptop, as for LightGBM and LEAR (`logs/nbeatsx_c5_qra_warmup.log`, 5 minutes):
      1. The quantiles of the network from 1 April 2023, saved as a member table (`logs/backtest/nbeatsx_interval_v4/week_from_2023-04-01.csv`).
      2. The asinh QRA for both years (`qra_asinh_of_week_from_2023-04-01.csv`). On the validation year it is the same as on Colab (difference 1.5·10⁻⁷).
    - In the warm-up year the network has the CRPS 8.67 and the median MAE 11.82; the asinh QRA has the CRPS 8.70 and the median MAE 11.67. Like the other QRA members, the asinh QRA is too wide there: 4.2 % of the prices lie below the 5 % quantile and 2.1 % above the 95 % quantile.
  - **For LightGBM, LEAR and NBEATSx C5 is complete** (727 days each from 1 April 2023). Missing is only the LSTM of v3 as a reference.
  - **The LSTM of v3 as a reference** (2026-12-25, nothing trained): it is not a member, so it needs only the validation year, and that exists from phase 3: model v3 refitted every month (P5, the LSTM on Colab), `logs/walk_forward/val_month.csv`, the same 363 days (prices equal up to 6·10⁻⁵). Validation year, against the prices of v4:

    | Model | MAE | RMSE | bias | extreme MAE | spikes hit (of 94) | false alarms spikes / negative |
    |---|---|---|---|---|---|---|
    | LSTM of v3 | 14.42 | 30.05 | −2.54 | 48.18 | 3 | 0 / 71 |
    | LightGBM of v3 | 13.39 | 27.67 | −0.65 | 40.46 | 21 | 23 / 72 |
    | model v3 (mean of the two) | 12.74 | 27.78 | −1.60 | 42.50 | 12 | 8 / 59 |
    | LightGBM of v4 | 11.65 | 24.54 | −0.77 | **34.43** | **41** | 27 / 74 |
    | BOA of LightGBM and NBEATSx (D4 preview) | **11.43** | 24.65 | −1.24 | 35.71 | 32 | 23 / 59 |

    Both candidates of v4 are better than model v3 in all four quarters (Diebold-Mariano p = 0.0002 for LightGBM, p < 0.0001 for the BOA), and far better on the spikes: the mean with the LSTM had cut the spikes of v3 to 12 hits. The number of v3 on the validation year is still flattered: the epochs of its LSTM were chosen on it (P4d). E2 repeats the comparison on the live days.

### Stage D: model selection and combination

- [x] **D0. Two comparisons of the models**, so that the model and its training are not mixed up (decided with the user on 2026-12-22): (1) **under equal conditions**: every model with the inputs of B on the same days, all retrained every month (the interval every model can afford; LEAR and LightGBM have it already, NBEATSx gets it from C4); it shows what is due to the model. (2) **in the best form**: every model with its own interval, loss and output from C; the members of the combination are chosen by this, because this is how they run live. The difference of (1) and (2) shows what each model's own training adds (LEAR on the validation year: monthly 14.60, daily 13.82). Compared NBEATSx runs always run on the same device.
  - **Done 2026-12-25** (`src/spotforecast/studies/comparison.py`, `scripts/compare_models.py`, `configs/comparison_v4.toml`, 4 tests; `logs/comparison_v4.log`, metrics `logs/comparison_v4.csv`; a minute from the saved forecasts). Every model on the same 363 days of the validation year; NBEATSx monthly and weekly both from the Colab T4 of C4.
    - **Under equal conditions** (1), each model averages over training windows as it does it: LightGBM the window average of B3 (365, 730 and 1461 days and all), LEAR its four windows (56, 84, 1092, 1456 days; B2, without the fuel prices of C2), NBEATSx the window average of C3 (365, 730, 1461 days).
    - Only LightGBM in the window average monthly had one seed (B3); seeds 2 and 3 were computed for this (4 minutes, `logs/d0_lgbm_month_window_average.log`, `logs/backtest/retraining_v4/month_window_average_seeds3.csv`), so that all three are means of three seeds (LEAR has no seed).

    | MAE, validation year | (1) equal conditions, monthly | (2) best form | own training adds | quarters better, DM p |
    |---|---|---|---|---|
    | LightGBM | **12.25** | **11.65** (daily) | +0.60 | 4, < 0.001 |
    | NBEATSx (median) | 13.67 (+1.41 behind, worse in 3 quarters) | 13.38 (weekly; +1.73 behind) | +0.29 | 3, 0.001 |
    | LEAR | 14.66 (+2.41 behind, worse in 4 quarters) | 14.07 (daily, gas and CO₂; +2.42 behind) | +0.59 | 3, 0.005 |
    | CRPS of the probabilistic form | | LightGBM QRA 9.09, NBEATSx 10.18, LEAR QRA 10.58 | | |

    - **The order is the same in both comparisons: LightGBM before NBEATSx before LEAR**, and the gap to LightGBM is significant in both (DM p < 0.001). So LightGBM does not lead only because it can afford to be retrained every day; under equal conditions it is still 1.4 ahead of NBEATSx.
    - **What the model does is larger than what its training adds.** The models differ by 1.4 to 2.4 €/MWh under equal conditions, while each model's own training adds 0.3 to 0.6.
    - **For LEAR the training of C2 adds as much as for LightGBM** (0.59 against 0.60), so the gap stays at 2.4. Of the 0.59, the daily recalibration gives about 0.46 (monthly 14.66, daily 14.20 in C2) and the gas and CO₂ price 0.13 (14.07).
    - **NBEATSx gains least** (0.29, weekly instead of daily), so its gap to LightGBM grows from 1.41 to 1.73. Under equal conditions it is better than LightGBM in the first quarter of 2025 (12.37 against 12.81), its weakest quarter is the fourth of 2024 (19.27).
    - **Spikes**: LightGBM hits by far the most spikes, and its daily retraining raises them from 25 to 41 of 94. NBEATSx and LEAR hit 12 to 16 in both forms. For the negative hours NBEATSx is as good as LightGBM under equal conditions (303 against 301 hit).
    - No decision: the members of the combination are taken in their best form, as planned. The comparison is for the report (E4).

- [x] **D1. Combination**: equal weights; Bernstein Online Aggregation (one weight per member that follows its recent errors); CRPS learning (below), so that the tails can come from another member than the centre.
  - **Prepared 2026-12-24** while C4 runs on Colab (`src/spotforecast/combination.py`, `src/spotforecast/studies/combination.py`, `scripts/combine.py`, `configs/combination_v4.toml`, 8 tests). The design (proposed 2026-12-24, **decided by the user on 2026-12-25**):
    1. **Online over the two years of C5**: the weights start equal on 1 April 2023 and move after every day with the prices of that day (known at 12:00 on D-1); only the validation year is scored, so its weights have a year of history.
    2. **BOA with the gradient trick** (Wintenberger 2017; the algorithm of CRPS learning, Berrisch and Ziel 2023): a learning rate per member that adapts to the scale of the losses, so nothing is tuned for it; through the tangent of the loss a single spike cannot move the weights far.
    3. **The settings are chosen online**, as Berrisch and Ziel do: weights for the day or per hour; a memory of all days, about 100 or about 20 days (forgetting 0, 0.01, 0.05); for CRPS learning the smoothing of the weights over the levels (Whittaker, penalty 0, 10, 100, 1000). All run side by side and each day takes the one with the lowest loss on the days before; nothing is tuned on the validation year.
    4. **The point forecast of the combination comes from the point members** (BOA on the absolute error), not from the median of the combined quantiles: in the warm-up year the median of the QRA on LEAR was clearly worse than LEAR itself (C5).
    5. **Members**:
       - point: LightGBM, LEAR and the median of NBEATSx;
       - quantiles: the four QRA members of C1 and C2, the quantiles of NBEATSx, and the asinh QRA on its median (C4, by the precedent of C1 and C2, decided 2026-12-25).
  - **Preview without NBEATSx, no decision** (2026-12-24, `logs/combination_v4_without_nbeatsx.log`, metrics `logs/combination_v4_without_nbeatsx.csv`, one minute), validation year:

    | Method | MAE / CRPS | against the best member | DM p | quarters better | note |
    |---|---|---|---|---|---|
    | LightGBM (best point member) | MAE 11.65 | | | | |
    | equal weights, point | 12.12 | −0.47 | 1.00 | | LEAR is 2.4 worse |
    | BOA, point | **11.56** | +0.09 | 0.04 | 3 | weights 0.78 / 0.22; extreme MAE 34.98 against 34.43 |
    | asinh QRA on LightGBM (best quantile member) | CRPS 8.93 | | | | |
    | equal weights, quantiles | 9.20 | −0.27 | 0.95 | | |
    | BOA on the CRPS | **8.80** | +0.13 | 0.013 | 3 | 5.2 % below the 5 %, 5.1 % above the 95 % quantile |
    | CRPS learning | 8.83 | +0.10 | 0.10 | 3 | |

    - **Without NBEATSx the members are too alike to gain much**: LightGBM and LEAR share the inputs of B, LEAR is 2.4 worse, and BOA gives LightGBM 78 % of the weight. A combination gains from members whose errors differ; whether NBEATSx is one shows only C5.
    - **CRPS learning moves the upper tail towards LEAR** (the two LEAR members together 39 % of the weight at the 95 % quantile, 24 % at the median), but at the outermost levels it is worse than the asinh QRA on LightGBM alone (pinball loss at 0.99: 0.85 against 0.68): only 1 % of the prices lie above the 99 % quantile, so the weights there learn from few days, and the smoothing pulls them towards the levels next to them. **A fixed task of D4** (below).
    - The settings chosen: weights per hour in all methods, mostly a memory of about 100 days (forgetting 0.01), smoothing 10.
  - **With NBEATSx, all members, no decision** (2026-12-25, `logs/combination_v4.log`, metrics `logs/combination_v4.csv`, one minute), validation year:

    | Method | MAE / CRPS | against the best member | DM p | quarters better | note |
    |---|---|---|---|---|---|
    | LightGBM (best point member) | MAE 11.65 | | | | 14.75 in the fourth quarter of 2024 |
    | median of NBEATSx | 13.38 | −1.73 | 1.00 | | 18.92 in the fourth quarter of 2024 |
    | equal weights, point | 11.93 | −0.28 | 0.92 | | |
    | BOA, point | **11.47** | +0.18 | 0.017 | 2 | weights 0.57 / 0.22 / 0.21 (LightGBM, LEAR, NBEATSx); extreme MAE 35.91 against 34.43 |
    | asinh QRA on LightGBM (best quantile member) | CRPS 8.93 | | | | pinball loss 0.49 / 0.68 at 0.01 / 0.99 |
    | equal weights, quantiles | 9.04 | −0.11 | 0.71 | | |
    | BOA on the CRPS | **8.68** | +0.24 | 0.005 | 3 | 4.9 % below the 5 %, 5.0 % above the 95 % quantile; pinball loss 0.45 / 0.81 |
    | CRPS learning | 8.72 | +0.21 | 0.031 | 3 | pinball loss 0.45 / 0.96 |

    Observations for D4, not decisions:
    - **NBEATSx doubles the gain of the combination, although alone it is 1.7 worse than LightGBM.** BOA on the CRPS gains 0.24 instead of 0.13, the point BOA 0.18 instead of 0.09. A combination needs members whose errors differ, and NBEATSx brings what was missing without it.
    - **The fourth quarter of 2024 is the weak spot.**
      - There every combination is worse than the best member alone: the point BOA 14.93 against 14.75, BOA on the CRPS 11.74 against 11.39. NBEATSx has its worst quarter there (18.92).
      - Probably the weights learnt in calm weeks follow the weeks of the Dunkelflaute only with a delay.
      - For the point BOA this also costs extreme MAE: +1.5, which raises the flag of the spike criterion. It hits 33 spikes against 41, with 20 false alarms against 27.
      - So the point BOA passes the gain and the DM test, but is better in only 2 of 4 quarters.
    - **The upper tail gets worse with NBEATSx.** The pinball loss at 0.99 is 0.81 for BOA on the CRPS (0.76 without NBEATSx) and 0.96 for CRPS learning (0.85), against 0.68 for the asinh QRA on LightGBM alone. At 0.01 the combinations are better than every member (0.45 against 0.49). This makes the fixed task of D4 on the outermost levels more pressing.
    - **CRPS learning stays behind BOA on the CRPS.**
      - With six members it has 24 × 23 × 6 weights, one per hour, level and member, and each learns from few days. The online choice mostly takes no smoothing (88 % of the days).
      - The weights per level do separate the members as intended. At the 5 % quantile the two NBEATSx members get half of the weight. At the median LightGBM gets 59 %. At the 95 % quantile the weight is spread: LightGBM 39 %, NBEATSx 34 %, LEAR 27 %.
    - **Point 4 of the design holds.** The median of the combined quantiles (MAE 11.65 and 11.68) is a worse point forecast than the point BOA (11.47).
    - **For D4**: the rule by which a combination replaces the best single member. The proposal below was replaced by the decision of the user (decision 13): several solutions are tried and the best is taken. The proposal of 2026-12-25, kept for the record:
      1. **Point forecast**: a combination is a model change, because it adds LEAR and NBEATSx to the live forecast. So it uses the rule of a model change, 0.5 €/MWh, as the combinations of phase 3 did (P4d). There is no seed condition, since the members are already means of their seeds; DM and the second criterion are reported. The point BOA (+0.18, better in only 2 of 4 quarters) fails this, and it would fail the rule of B too. **So the point forecast of v4 is LightGBM alone** (reconciled, if D2 passes; it did not, and D4 then chose the split of the hours).
      2. **Quantiles**: in C the probabilistic output of every model was decided by the rule of B on the CRPS (QRA against the quantile models, C1, C2 and C4). So the combination of the quantile members uses the same rule against the best quantile member: 0.1 CRPS, 3 of 4 quarters. The second criterion is the pinball loss at 0.01 and 0.99 and the calibration of the outer levels (the task below). BOA on the CRPS passes for now (+0.24, 3 quarters, DM p 0.005), with the flag at 0.99. Under the rule of a model change (0.5) it would fail, and the quantiles would be the asinh QRA on LightGBM alone (CRPS 8.93).
      3. **The cost of the probabilistic combination**: LEAR every day (minutes on the CPU) and NBEATSx every week (about 14 minutes on the CPU) run live for the quantiles only, for a CRPS 2.7 % lower and better calibrated outer levels.
      4. **Event probabilities**: they come from the chosen quantiles, one distribution for everything. Another source is used for an event only if it is significantly better (DM on the daily Brier score, p < 0.05).
- [x] **D2. Reconciliation of hours and blocks** (THieF, Lipiecki et al. 2025): forecasts of the means of blocks of 2 to 24 hours, the daily mean included, reconciled with the hourly forecasts.
  - **The paper, read in full** (Lipiecki, Bilińska, Kourentzes and Weron 2025, arXiv 2508.11372, forthcoming in the International Journal of Forecasting):
    - **The hierarchy**: all divisors of 24, blocks of 1, 2, 3, 4, 6, 8, 12 and 24 hours, 60 nodes a day, aggregated by the mean.
    - **The base models**: one model for each of the 60 blocks. Inputs: the lags of the block, the load and wind forecast of the block, the coal and gas price, and the weekday. Four model classes; the trees are XGBoost.
    - **The reconciliation**: MinT with W from the errors, with the correlations shrunk. Ledoit–Wolf towards constant correlation and Schäfer–Strimmer towards the diagonal were about equally good. A diagonal W alone gained less and sometimes lost.
    - **Scope**: point forecasts only; quantiles are left to future work.
    - **Results for Germany 2021 to 2024**: the MAE falls by 1.2 to 4.4 % for the hours and by 2 to 11.7 % for the daily mean, significant at every level. The trees gain most (XGBoost −4.4 % for the hours, −11.7 % for the daily mean).
  - **Prepared 2026-12-25; the block forecasts ran on the laptop** from 17:34 to 21:50 (three processes, one per seed, 4 hours 15 minutes; `logs/reconciliation_v4_blocks_seed1.log` to `seed3.log`), the reconciliation then took one minute (`logs/reconciliation_v4_run.log`). Code: `src/spotforecast/models/blocks.py`, `src/spotforecast/reconciliation.py`, `src/spotforecast/studies/reconciliation.py`, `scripts/reconcile.py`, `configs/reconciliation_v4.toml`, 8 tests. Computing only: if the user decides otherwise, only the computing time is lost.
  - **The design** (proposed 2026-12-25, **decided by the user the same day**), with the reason wherever it departs from the paper:
    1. **LightGBM first**: it is the strongest member, and trees gained most in the paper. LEAR and NBEATSx follow only if LightGBM gains clearly; blocks for NBEATSx would need Colab again.
    2. **The hours are the daily LightGBM of C5 as it is.** The blocks get one LightGBM per block length, 7 models with the block index as an input, not one per block (36 models). This is the structure of the hourly LightGBM, which learns all 24 hours in one model. The inputs of B1 are averaged over the block.
    3. **The blocks are retrained every week**, with the window average of B3 and three seeds as the hours.
       - Measured: one refit of the seven lengths takes 40 seconds alone, the hours 14 seconds.
       - Daily refits would take about 11 hours of laptop time for three years, weekly about 4.
       - B3 found weekly only 0.1 worse than daily for the hours.
    4. **W from the out-of-sample errors of the 364 days before each day**, as the window of the QRA, shrunk by Schäfer–Strimmer (MinT shrink). The paper estimates W on the errors of the training sample, but the trees fit their training days too closely for that: their in-sample errors would make them look far more accurate than they are.
    5. **Two hierarchies, the cheaper first**: the hours with the daily mean only (one more model), then all levels. Each is judged by the rule of B on the hourly MAE against the choice before it, at first the hourly LightGBM. Also reported: the MAE of every level before and after the reconciliation (as table 1 of the paper), and of the daily mean.
    6. **Over the two years of C5, like the members**: base forecasts from 28 March 2022, reconciled from 1 April 2023, scored on the validation year. If a hierarchy passes, the reconciled LightGBM replaces the LightGBM in the combination: as the point member, and as the source of the QRA. Then D1 and D3 are run again.
    7. **The quantiles are not reconciled.** The paper leaves this open too; the quantile members get the reconciled point forecast through the QRA.
  - **Result (2026-12-25): no hierarchy passes, the hourly LightGBM stays.** Validation year, each against the choice before it (`logs/reconciliation_v4.csv`, the levels in `logs/reconciliation_v4_levels.csv`, the forecasts in `logs/backtest/reconciliation_v4/`):

    | Hierarchy | MAE | gain, quarters better, DM p | MAE of the daily mean | extreme MAE | spikes hit | false alarms spikes / negative | passes |
    |---|---|---|---|---|---|---|---|
    | hours (LightGBM of C5) | 11.653 | start | 7.97 | 34.43 | 41 | 27 / 74 | |
    | hours and daily mean | 11.709 | −0.056, 2 of 4, 0.84 | 8.03 | 34.91 | 38 | 29 / 65 | no |
    | all levels | 12.040 | −0.388, 1 of 4, 0.98 | 8.35 | 35.97 | 34 | 32 / 66 | no |

    - **Why: the block models are worse than the hourly forecast averaged over the block, at every level.** MAE per level, validation year:

      | Level (hours) | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
      |---|---|---|---|---|---|---|---|---|
      | the block models (the base forecasts) | 11.65 | 11.38 | 11.06 | 10.80 | 10.27 | 10.10 | 9.54 | 8.94 |
      | the hourly forecast averaged (bottom-up) | 11.65 | 11.17 | 10.78 | 10.36 | 9.80 | 9.53 | 8.73 | 7.97 |
      | reconciled, hours and daily mean | 11.71 | 11.22 | 10.83 | 10.41 | 9.88 | 9.57 | 8.80 | 8.03 |
      | reconciled, all levels | 12.04 | 11.54 | 11.14 | 10.73 | 10.17 | 9.88 | 9.12 | 8.35 |

      MinT pulls the hours towards forecasts that know less than the hours themselves; with all levels it pulls more and loses more. The shrinkage was mild (mean intensity 0.085 and 0.089). The likely reason why it differs from the paper: there every block has its own model, here the hourly LightGBM learns all 24 hours in one model from 24 rows a day, while a block model of k hours has 24/k rows a day and inputs averaged over the block, so it sees the same information less sharply. This is an explanation, not a test.
    - **The spike false alarms are not reduced** (the question of the user from D4): of the 27 hours above 250 €/MWh without a spike, 26 stay above 250 with the daily mean (mean overshoot 93 against 88 €/MWh), with all levels 26 (116). On 5 of their 11 days the daily mean of the hourly forecast was off by less than 10 €/MWh: the overshoot lies in the shape of the day, the peaks, which a correction of the level cannot reach. On the 4 days with a level 24 to 69 €/MWh too high (7 November, 13 December 2024, 16 and 21 January 2025) the daily mean corrected one by 9 €/MWh and made 13 December worse by 13. The negative false alarms fell from 74 to 65, at 6 fewer negative hours hit.
    - **Consequences**: LEAR and NBEATSx get no blocks (point 1 of the design). D2 gives D4 no candidate: the reconciled LightGBM is worse on the MAE and on the spike hours, the very hours the split of D4 gives to LightGBM. The shifted QRA files (`<variant>_qra.csv`, `<variant>_qra_asinh.csv`) are written but not used. D1, D3 and D4 keep their inputs and are not run again.
- [x] **D3. Event probabilities** for prices above 250 and below 0 €/MWh from the combined quantiles, recalibrated for these events (outcome-conditional recalibration, Wessel et al. 2026); Brier score and reliability diagram. A separate spike classifier (Hagfors et al. 2016) only if the quantiles are badly calibrated.
  - **Prepared 2026-12-25** while C5 of NBEATSx runs on Colab (`src/spotforecast/events.py`, `src/spotforecast/studies/events.py`, `scripts/event_probabilities.py`, `configs/events_v4.toml`, 7 tests). The method (proposed 2026-12-25, **decided by the user the same day**): the distribution function from the quantiles, linear between them and with an exponential tail through the two outermost quantiles beyond them; recalibrated for each event by Platt scaling, $p' = \sigma(a + b\,\mathrm{logit}\,p)$, fitted every day on the days before, over the two years of C5. The frequency of the events moves (459 negative hours in the validation year, 5.3 %), so the fit uses all days before or the last 365, 180 or 90, chosen online by the Brier score on the days before, as the combination chooses its settings; a window chosen on the validation year itself would have been tuned there (it was looked at once: 180 days would have been best for the negative prices). Wessel et al. were read only in the abstract; the Platt scaling per event is the simplest recalibration for an event of interest, their method is not reproduced.
  - **Preview without NBEATSx, no decision** (2026-12-25, `logs/events_v4_without_nbeatsx.log`, scores `logs/events_v4_without_nbeatsx.csv`, two minutes), validation year, Brier score (skill against the climatology of the same hour over the last year):

    | Source | spike > 250 (94 hours), raw | recalibrated | negative < 0 (459 hours), raw | recalibrated |
    |---|---|---|---|---|
    | BOA on the CRPS | 0.0075 (0.30) | 0.0074 (0.30) | 0.0182 (0.62) | **0.0165 (0.65)** |
    | CRPS learning | 0.0076 (0.28) | 0.0077 (0.28) | 0.0181 (0.62) | **0.0165 (0.65)** |
    | asinh QRA on LightGBM | **0.0073 (0.31)** | **0.0073 (0.32)** | 0.0184 (0.61) | 0.0172 (0.64) |
    | the point forecast as yes or no (BOA on the CRPS, its median) | 0.0101 | | 0.0267 | |
    | climatology | 0.0106 | | 0.0474 | |

    - **The probabilities are worth more than the yes or no of the point forecast**: the Brier score is about 25 % lower for spikes and 38 % lower for negative prices.
    - **The recalibration helps the negative prices** (Brier 9 % lower, before it the probabilities were too low: the mean 4.0 % against a frequency of 5.3 %), for the spikes it changes little.
    - **The spike probabilities are too confident at the top**: the 34 hours with a probability above 0.8 (asinh QRA on LightGBM, recalibrated) had a spike in 62 % of the cases, those from 0.6 to 0.8 in 57 %; below 0.6 the probabilities fit. One slope of the Platt scaling cannot flatten only the top. For D4, with NBEATSx: whether this remains, and only then the separate spike classifier of the plan.
  - **With NBEATSx, no decision** (2026-12-25; its log was overwritten by the run below, which contains the same numbers), the combinations with all members, validation year, Brier score (skill):

    | Source | spike > 250, raw | recalibrated | negative < 0, raw | recalibrated |
    |---|---|---|---|---|
    | BOA on the CRPS | 0.0076 (0.29) | 0.0077 (0.28) | 0.0173 (0.63) | **0.0161 (0.66)** |
    | CRPS learning | 0.0077 (0.27) | 0.0078 (0.26) | 0.0174 (0.63) | 0.0165 (0.65) |
    | asinh QRA on LightGBM | **0.0073 (0.31)** | **0.0073 (0.32)** | 0.0184 (0.61) | 0.0172 (0.64) |
    | quantiles of NBEATSx | 0.0102 (0.04) | 0.0101 (0.05) | 0.0186 (0.61) | 0.0185 (0.61) |
    | the point forecast as yes or no (BOA on the CRPS, its median) | 0.0094 | | 0.0254 | |
    | climatology | 0.0106 | | 0.0474 | |

    - **Negative prices**: with NBEATSx the combination is slightly better (0.0161 against 0.0165) and the best of all sources.
    - **Spikes**: the combinations are slightly worse with NBEATSx (0.0077 against 0.0074). NBEATSx alone has almost no skill there: its mean probability is 0.43 % against a frequency of 1.08 %, so its upper quantiles are too low. The best spike source stays the asinh QRA on LightGBM alone.
    - **The overconfidence at the top remains**: hours above 0.8 had a spike in 60 % of the cases for BOA on the CRPS (37 hours) and 59 % for CRPS learning (34 hours). A probability above 0.8 means that already the 20 % quantile lies above 250 €/MWh. So these are false alarms in the middle of the distribution on days of high prices, not the 99 % quantile of the D4 task. The condition of the plan for the separate spike classifier is met. By the rule "the cheaper first", a recalibration that can bend only the top goes first (e.g. isotonic regression on the days before, online like the Platt scaling), then the classifier (proposal for D4).
  - **Isotonic regression and the choice by decision 13** (2026-12-25, `logs/events_v4.log`, scores `logs/events_v4.csv`, probabilities `logs/backtest/events_v4/`; 8 tests, about 40 minutes). The isotonic regression (the non-decreasing step function of $p$ closest to the yes or no, `sklearn`) is a second recalibration next to the Platt scaling, on the same windows; method and window are chosen online by the Brier score on the days before. The probabilities come from the quantiles chosen in D4 (`final`: BOA of LightGBM and NBEATSx with the upper tail of the asinh QRA on LightGBM); along raw → Platt → Platt or isotonic, and then the other sources in the chosen version, a step replaces the choice only if its Brier score is lower and DM p < 0.05 (`reference`, `alpha` in `configs/events_v4.toml`).

    | Quantiles chosen in D4, validation year | spike > 250 (94 hours), Brier (skill) | negative < 0 (459 hours), Brier (skill) |
    |---|---|---|
    | raw | **0.0075 (0.29)** | **0.0176 (0.63)** |
    | Platt | 0.0075 (0.30), DM p 0.46 | 0.0168 (0.64), DM p 0.12 |
    | Platt or isotonic | identical: the isotonic regression was never chosen | identical |
    | best other source, raw | asinh QRA on LightGBM 0.0073, DM p 0.18 | BOA on the CRPS 0.0173, DM p 0.11 |

    - **Result: the raw probabilities of the chosen quantiles**, for both events; no recalibration and no other source is significantly better. D3 is run again whenever the quantiles chosen in D4 change.
    - **Why the isotonic regression does not help**: it can learn the top only from hours that had a high probability, and the warm-up year had 14 spike hours and not one probability above 0.8 (from 0.6 to 0.8: 3 hours). Fitted on the warm-up year it maps everything above 0.7 to 0.67, from those 3 hours; on the days before, its Brier score was never lower than that of the Platt scaling.
    - **Where the overconfidence comes from**: 32 hours above 0.8 in the validation year, a spike in 69 % of them (forecast 94 %): 20 in December 2024 with 80 % hits, 5 in November (60 %), 6 in January (33 %). They are a few days of the Dunkelflaute that nothing before them shows. Their share of the Brier score is small: the reliability term of the top bin is about 32 × (0.936 − 0.688)² / 8712 ≈ 0.0002 of 0.0075.
    - **The separate spike classifier is not built** (my decision under decision 13; the user can object): outside the top bin the spike probabilities are calibrated (mean 1.11 % against a frequency of 1.08 %, the bins up to 0.4 fit); a classifier would learn the top from the same few days and be scored on the same 94 hours, so a significant gain is unlikely; and the training years with many hours above 250 €/MWh are the gas crisis of 2022, another regime. The top bin is watched in E2.
    - **Negative prices**: in the warm-up year the raw probabilities are calibrated (Platt slightly worse, Brier 0.0159 against 0.0154); in the validation year they are too low in the middle (forecast 0.30, observed 0.49 in 164 hours; 459 negative hours against 302 the year before). The Platt scaling over its window helps in the second and third quarter and loses in the first, not significantly. The raw ones stay; as negative prices become more frequent with solar, E2 looks at their calibration as well.
- [x] **D4. Selection** of the members and the combination by the rules; nothing of A to C changes here.
  - [x] **The outermost levels of the combination** (to be done in any case, decided by the user on 2026-12-24). In the preview of D1 the combination is worse at the 99 % quantile than the asinh QRA on LightGBM alone (pinball loss 0.85 for CRPS learning and 0.76 for BOA on the CRPS against 0.68); at the 1 % quantile CRPS learning is slightly worse (0.51 against 0.49), BOA better (0.46). With NBEATSx (D1, 2026-12-25) it is worse at the top: 0.96 for CRPS learning and 0.81 for BOA on the CRPS, while at the bottom both are better than every member (0.45). With all members, NBEATSx included:
    1. **Measure** for every member and every method the pinball loss of every level from 0.9 up and from 0.1 down, and the share of prices beyond the 1 % and the 99 % quantile (it should be 1 % each), per quarter.
    2. **Look at why**: the weights of the outer levels over time. With weights per hour the 99 % quantile of one hour is exceeded on about 1 % of the days, about 3 to 4 times a year, so its weights learn from very few days; the smoothing then pulls them towards the levels next to them, and it runs over the index of the levels, although the grid is denser in the tails (0.01, 0.025, 0.05).
    3. **Candidates**, each by the rule and the cheaper first: weights for the day instead of per hour at the outer levels (24 times as many exceedances to learn from); the smoothing on the scale of the levels instead of their index, or none at the outer levels; the outer levels from the best tail member alone (chosen on the warm-up year); recalibrating the outer quantiles afterwards (as in D3).
    4. **Criterion**: the CRPS of the whole distribution must not get worse (the rule of B); the pinball loss at 0.01 and 0.99 and the calibration of the outer levels are the second criterion, like the spike criterion for point forecasts.
    - **Steps 1 and 2 done 2026-12-25** (from the saved forecasts, no training):

      | Pinball loss, validation year | 0.01 | 0.025 | 0.975 | 0.99 | beyond q0.01 / q0.99 | 0.99 in 2024Q4 | 0.99, warm-up year |
      |---|---|---|---|---|---|---|---|
      | asinh QRA on LightGBM | 0.49 | 1.01 | **1.40** | **0.68** | 1.7 % / 1.3 % | **1.08** | **0.539** |
      | quantiles of NBEATSx | 0.59 | 1.22 | 2.44 | 1.76 | 2.3 % / 2.1 % | 4.32 | 0.620 |
      | BOA on the CRPS | **0.45** | **0.94** | 1.51 | 0.81 | 0.9 % / 0.9 % | 1.53 | 0.542 |
      | CRPS learning | 0.45 | 0.94 | 1.62 | 0.96 | 1.1 % / 1.0 % | 1.97 | 0.546 |

      - **The combinations are calibrated at the outermost levels**: about 1 % of the prices lie beyond the 1 % and the 99 % quantile, as they should. So recalibrating the outer quantiles afterwards (candidate 4) has little to correct.
      - **The gap at 0.99 is the Dunkelflaute.** By month, BOA on the CRPS against the asinh QRA on LightGBM: November 2024 1.75 against 1.37, December 2.25 against 1.37; in the other quarters both are about equal. In the warm-up year there is no gap (0.542 against 0.539).
      - **Why**: the weights do follow the episode. On the spike hours of 4 to 13 December the asinh QRA on LightGBM gets 41 % to 89 % of the weight, NBEATSx 16 % down to 1 %. But a combined quantile is a weighted mean of the quantiles of the members, and on a spike day the other members have far lower upper quantiles. On 12 December at 17:00 the price was 936 €/MWh: the 99 % quantile of NBEATSx was 393, of LEAR 905, of the combination 1235, of the asinh QRA on LightGBM 1363. The asinh scale makes the upper quantiles of a QRA grow faster than linearly with the forecast; a mean with members on the price level cannot follow that.
      - **Consequence for the candidates of step 3**:
        - Weights for the day at the outer levels (1) and the smoothing on the scale of the levels (2) do not address the cause: the weights already move.
        - The outer levels from the best tail member alone (3) does. On the warm-up year, chosen there without the validation year, the best member at 0.975 and 0.99 is the asinh QRA on LightGBM (1.02 and 0.54).
        - Member selection is a further candidate of D4: the quantile combination without the members on the price level, or without the quantiles of the NBEATSx network, whose upper tail is the lowest on spike days.
    - **Steps 3 and 4 done 2026-12-25** (in the selection below): the candidate "outer levels from the best tail member" takes the quantiles 0.975 and 0.99 from the member with the lowest pinball loss there on the warm-up year (the asinh QRA on LightGBM, chosen without the validation year) and sorts the levels again. Its criterion (`decide_by = "tails"`): the CRPS not significantly worse, the pinball loss at 0.99 lower and at 0.01 not higher. On the BOA of LightGBM and NBEATSx: CRPS 8.704 against 8.711, pinball loss at 0.99 0.682 against 0.788, at 0.01 unchanged (0.437), 1.3 % of the prices above the 99 % quantile → kept. Weights for the day and another smoothing were not built, since the weights already move (step 2).
  - **Preview of the selection, without D2** (2026-12-25, `src/spotforecast/studies/final_selection.py`, `scripts/select_final.py`, `configs/final_v4.toml`; `logs/final_v4.log`, metrics `logs/final_v4.csv`, forecasts `logs/backtest/final_v4/`; one minute). By decision 13: the candidates from the simplest to the most elaborate, each against the choice before it; the chosen one also against the first candidate ("discuss on first", the spike and tail flags of the rules with a tolerance of 5 %).

    Point forecast, validation year, with the guard of decision 14 (rerun 2026-12-25; without it the chain had gone LightGBM → BOA with LEAR → BOA with NBEATSx). The change of the MAE on the spike and the negative hours with its 95 % interval from a bootstrap over the days:

    | Candidate | MAE | gain on the choice before, DM p | MAE on the 94 spike hours, change [95 %] | MAE on the 459 negative hours, change [95 %] | spikes hit | false alarms spikes / negative | chosen |
    |---|---|---|---|---|---|---|---|
    | LightGBM | 11.653 | start | **151.8** | **10.4** | **41** | 27 / 74 | yes |
    | BOA of LightGBM and LEAR | 11.560 | +0.093, 0.042 | +2.9 [+0.1, +5.4] | | 35 | 24 / 55 | no: spikes |
    | BOA of LightGBM and NBEATSx | 11.431 | +0.222, < 0.001 | +4.6 [+1.8, +7.0] | +0.6 [+0.1, +1.2] | 32 | 23 / 59 | no: spikes, negative |
    | the hours split: LightGBM where the chosen quantiles reach an extreme, else the BOA of LightGBM and NBEATSx | **11.421** | +0.232, < 0.001 (4 of 4 quarters) | +0.0, not worse | −0.0, not worse | **41** | 27 / 74 | **yes** |
    | BOA of all three | 11.469 | −0.049 against the split, 0.75 | +6.0 [+1.6, +9.7] | | 33 | 20 / 50 | no: spikes |

    Quantiles, validation year:

    | Candidate | CRPS | gain on the choice before, DM p | chosen | pinball 0.01 / 0.99 | beyond q0.01 / q0.99 |
    |---|---|---|---|---|---|
    | QRA on LightGBM | 9.085 | start | | 0.600 / 1.042 | 1.5 % / 1.6 % |
    | asinh QRA on LightGBM | 8.928 | +0.157, 0.027 | yes | 0.491 / 0.684 | 1.7 % / 1.3 % |
    | BOA of the two QRA on LightGBM | 8.906 | +0.022, 0.026 | yes | 0.476 / 0.722 | 1.4 % / 1.3 % |
    | BOA with the two QRA on LEAR | 8.800 | +0.106, 0.022 | yes | 0.459 / 0.759 | 1.0 % / 1.1 % |
    | BOA with the network and the asinh QRA of NBEATSx instead | 8.711 | +0.088, 0.044 | yes | 0.437 / 0.788 | 0.9 % / 1.0 % |
    | the same with the upper tail of the asinh QRA on LightGBM | 8.704 | +0.007, 0.075 | **yes** (tail criterion) | **0.437 / 0.682** | 0.9 % / 1.3 % |
    | BOA of all six | 8.684 | +0.020, 0.36 | no | 0.446 / 0.812 | 0.9 % / 0.9 % |
    | CRPS learning of all six | 8.716 | −0.012, 0.56 | no | 0.450 / 0.961 | 1.1 % / 1.0 % |
    | BOA of all six with the upper tail | 8.673 | +0.031, 0.27 | no | 0.446 / 0.683 | 0.9 % / 1.2 % |
    | BOA of all six without the network quantiles | 8.754 | −0.050, 0.86 | no | 0.458 / 0.771 | 0.9 % / 1.0 % |

    - **LEAR is not needed live**: in both chains NBEATSx in place of LEAR is significantly better, and adding LEAR to it is not.
    - **The quantiles keep the tail of the best single member**: the flags at 0.99 along the chain (+6 %, +5 % against the choice before) are gone with the upper tail (0.682 against 0.684 for the asinh QRA on LightGBM alone), and at 0.01 the combination is better than every member.
    - **The point forecast was a trade-off for the user**: the BOA of LightGBM and NBEATSx is 0.22 better than LightGBM alone (DM p < 0.001, 3 of 4 quarters), with fewer false alarms (23 against 27 for spikes, 59 against 74 for negative prices), but on the extreme hours it is worse: extreme MAE +1.3, 32 spikes hit against 41. A mean of two models is pulled towards the lower one on spike hours: both forecast about 255 €/MWh on the spike hours, where the price was 379 on average. The difference in hits is a threshold effect (the 9 hours that only LightGBM hits lie within 25 €/MWh of 250 in both forecasts), the difference in the size of the error is not (every quarter with spikes, the interval above zero).
    - **Decision 14 alone would have left LightGBM alone**: every direct combination is significantly worse on the spike hours. The quantiles and the event probabilities stay those of the combination, which at the 99 % level is as good as the best tail member.
    - **The hours split** (asked by the user on 2026-12-25 after decision 14, "who does what" as in the quantiles; `split` in `src/spotforecast/studies/final_selection.py`): LightGBM in the hours in which the chosen quantiles reach an extreme price, the 99 % quantile above 250 or the 5 % quantile below 0 €/MWh, which is the same as a spike more likely than 1 % or a negative price more likely than 5 % (the distribution function of D3 meets the quantiles at their levels); the BOA of LightGBM and NBEATSx in all other hours. These are 17 % of the hours of the validation year. The combination gains where the errors of its members partly cancel (the hours from 150 to 250 €/MWh: −0.7) and loses on the extremes, where all members are too low and the mean follows the lowest; the split keeps the first and avoids the second. **Chosen**: MAE 11.421 (−0.23 against LightGBM, DM p < 0.001, better in all four quarters, RMSE 24.40 against 24.54), on the spike and negative hours exactly as LightGBM. The levels were not tuned: they are the outermost levels on the side of each event at which the probability exceeds about its frequency. But the idea came after the validation year had been looked at (several thresholds were tried there, the base rates were best); E2 is the honest check. In the warm-up year, where the weights are still learning, the split is slightly worse on the negative hours (+0.08 [+0.01, +0.17]).
    - **The false alarms** (asked by the user on 2026-12-25), LightGBM and the split alike, validation year:
        - The 74 false alarms below 0 €/MWh are not outliers: the price was below 5 €/MWh in 68 of them and below 20 in all (the median forecast −3.9, the median price 0.1, the median error 5 €/MWh). The price stopped at zero instead of going below.
        - The 27 false alarms above 250 €/MWh lie on 11 days of high prices, the price was 174 to 248 €/MWh (18 of them above 200), the median overshoot 85 €/MWh; most on days of the Dunkelflaute in November to January, with a spike probability of 0.5 to 0.99. The forecast is not wild there, the days were uncertain, and the quantiles show it.
        - Fewer false alarms in the point forecast cost spike hits and a larger error on the spikes (the direct combinations: 20 to 24 false alarms, 32 to 35 hits), against decision 14. The absolute and the Huber loss were 0.27 worse in C1 and gave more false alarms below zero.
        - A warning taken from the event probability instead of the point forecast sets the balance with a threshold: above 0.6 29 spikes hit with 17 false alarms, above 0.5 36 with 27, above 0.4 42 with 37 (the point forecast: 41 with 27); for negative prices above 0.4 310 hits with 69 false alarms, better on both counts than the point forecast (305 with 74). Proposal for E1: the live output carries the price, the quantiles, the probabilities and a warning with a threshold the user chooses by what a missed spike and a false alarm cost. The user (2026-12-25): no change for now; first see whether D2 reduces the false alarms.
    - **D2 gives no candidate** (2026-12-25, see D2): the reconciled LightGBM fails the rule of B and is worse on the spike hours, so this selection is the final one of D: **the point forecast is the split** (LightGBM in the hours in which the chosen quantiles reach an extreme price, the BOA of LightGBM and NBEATSx in all others, MAE 11.42), **the quantiles the BOA of the LightGBM QRA and NBEATSx with the outer upper levels from the asinh QRA on LightGBM** (CRPS 8.70), the event probabilities raw from these quantiles (D3). D1, D3 and the selection are not run again, their inputs are unchanged. Open for E1: the warning threshold (deferred by the user).

### Stage E: freeze and test

- [ ] **E1. Freeze**: configs and code committed, the date in the report.
- [ ] **E2. The test** (go-ahead of the user, once; **given on 2026-12-26**, decision 1: now, with the live days to the last day of a new download, about eight weeks): the downloads refreshed under new file names; the walk-forward of v4 and v3 over the live days from 29 October 2026; a report with all metrics of the rules and Diebold-Mariano against v3; in addition the seen period April 2025 to October 2026, with the note of phase 3.
  - **Prepared 2026-12-26.**
    - **Data**: a new snapshot of 2026-12-26 (`python scripts/download_data.py --date 2026-12-26`, 4 minutes from the caches). SMARD ends on 24 December, 23:00, over the holidays, so the test runs from 1 April 2025 to 24 December 2026, the live days from 29 October to 24 December (57 days). Checked against the snapshot of 2026-12-20: all four files are identical until 29 October 2026 (SMARD until 1 October), only some Dutch forecasts of November and December were filled in later; the live days have no gaps.
    - **Configs**, which differ from the frozen ones only in the data (checked): `data_v4_test` (the new files; the walk-forward of a study runs over the test), `lgbm_b1_test`, `nbeatsx_c3_test`, `test_v4_lgbm` and `test_v4_nbeatsx` (the variants of C5, unchanged); for v3 `data_v3_live`, `lstm_v3_live`, `lgbm_v3_live` and the split `live` of `scripts/v3_walk_forward.py`: from 29 October, refitted on 29 October and then every month, so v3 is not run again on its own test period (needs `--final` and `--end`).
    - **Check**: LightGBM on the new snapshot reproduces its cached forecast of 31 March 2025 exactly (difference 0.0).
    - **LightGBM started 2026-12-26 at 10:57** in four processes (1 April to 7 September 2025, to 8 February 2026, to 12 July 2026, to 24 December 2026; `logs/test_v4_lgbm_q1.log` to `q4.log`; about 6.7 forecast days a minute together, so about 4.7 hours for 630 days with 3 seeds). NBEATSx and the LSTM of v3 on Colab (cells under "Colab runs of phase 4").
    - **The test run** (`src/spotforecast/studies/final_test.py`, `scripts/test_v4.py`, `configs/test_v4.toml`, 5 tests in `tests/test_final_test.py`): it takes the members before the test from their caches of C5 and in the test from the walk-forward of E2, fits the QRA of every test day on the 364 days before it, runs the frozen combinations of D4 from 1 April 2023 without a break, and takes the probabilities raw from the quantiles (D3). It refuses to load a variant whose test forecasts are not all cached (loading would train them). Before scoring it must reproduce D4: `python scripts/test_v4.py --check` (done 2026-12-26, 1 minute, `logs/test_v4_check.log`): the QRA of the last 28 days before the test (largest difference 5.7e-14 on LightGBM; 1.2e-4 EUR/MWh on NBEATSx, whose forecasts of C5 were saved in single precision after its QRA was fitted on them in double precision, so this check allows 1e-3), the combined quantiles and point forecast of both years before the test (1.1e-13 and 5.7e-14), the probabilities of D3 (6.7e-16). The members go to the combination as read, not through a file: written and read again as CSV their last digit can change, and on 3 April 2023, the third day of the combination, its online settings tie, so the first try of the check differed there by 0.06 EUR/MWh and only there. `python scripts/test_v4.py --final` then scores the test once, against v3: the live days, the seen period and both together (the metrics of the rules, Diebold-Mariano, the change of the extreme MAE with its bootstrap interval, the CRPS and the calibration, the Brier scores), in `reports/v4/test_results_v4.md` with the forecasts of every hour in `reports/v4/forecasts_v4_test.csv`.
- [ ] **E3. Export** of the final models (`models/v4/`) for live forecasts.
- [ ] **E4. Documentation**: the method document (P7) for phases 3 and 4, the results and explanation notebooks of v4 (with the gas coefficient of LEAR over time, from C2), the README.

### Losses

The yardstick stays fixed (the metrics of the rules); the loss is free and is decided on the validation year like any other setting (C1, C3); the model modules get the new losses as options. The MAE is minimized by the median of the price given the inputs, the squared error by the mean: LightGBM v3 trained on the squared error, the LSTM on Huber, both were judged by the MAE.

| Loss | Estimates | Why it is a candidate | Risk |
|---|---|---|---|
| squared error (LightGBM v3) | the mean | spikes pull the forecast up | does not match the MAE |
| absolute error, pinball at 0.5 | the median | matches the MAE exactly | says nothing about the risk of spikes |
| Huber (LSTM v3) | between both | robust | the threshold has to be chosen |
| several quantiles (pinball) | median and tails | the risk of spikes; the basis of CRPS learning | more outputs; whether the median improves too shows only the measurement |
| Johnson SU distribution (log-likelihood) | the whole distribution with heavy tails | better than LEAR and DNNs on German prices (Marcjasz et al. 2023) | the training can be unstable |
| CRPS directly | the whole distribution | more robust than the log-likelihood | |
| asinh target | the median after the transformation | up to 14.6 % lower errors for LEAR (Uniejewski 2025) | can make spikes worse; decided in B2 with the spike criterion |
| spike hours weighted higher | | hits spikes more often | more false alarms; only with the false alarms as criterion |

The pinball loss of a quantile forecast $q$ at level $\tau$ for the price $y$ is $L_\tau(q, y) = \tau\,(y - q)$ if $y \ge q$ and $(1-\tau)\,(q - y)$ otherwise: at $\tau = 0.95$ a forecast that is too low costs 0.95 per €/MWh, one that is too high 0.05, so the quantile rises until only 5 % of the prices lie above it.

### CRPS learning

The CRPS scores a forecast distribution $F$ against the price $y$; it is the pinball loss averaged over all levels,

$$\text{CRPS}(F, y) = 2\int_0^1 L_\tau(q_\tau, y)\,d\tau ,$$

and equals the absolute error for a point forecast: it is the MAE of distributions, and it cannot be gamed by forecasting extremes all the time. CRPS learning (Berrisch and Ziel 2023; for the 24 hours of a day 2024) combines the quantile forecasts $q_{k,\tau,d}$ of the members $k$ as

$$\tilde q_{\tau,d} = \sum_k w_{k,\tau,d}\; q_{k,\tau,d} :$$

every quantile level $\tau$ has its own weights; after every day they move towards the members whose pinball loss at that level was lower recently (online, like Bernstein Online Aggregation); they are smoothed over the levels (and the hours), so that neighbouring quantiles do not jump. If LightGBM is better in the upper tail and NBEATSx in the centre, the 95 % quantile comes mostly from LightGBM and the median from NBEATSx, which equal weights or one weight per member cannot do. Every member needs quantiles: NBEATSx through its output (C3), LightGBM through one model per level (C1), LEAR through quantile regression on its forecasts (C2). The authors' implementation is the R package `profoc`; in Python the core is a few dozen lines. Nitka and Weron (2023) found more accurate forecasts with it, but no extra profit in a bidding study.

### The risk of extreme prices

Two different aims:

- **Hitting spikes more often** needs information in the inputs; no method hits a spike that the inputs do not show. In v4: outages and margin (A2), corrected load forecast (A4), forecasts of the neighbours (A2), the Swiss price of D (A3; it carries the level more than the spikes).
- **Making the risk visible**: quantiles and distributions (C1, C3), combined with weights per quantile (D1) and recalibrated for the events (D3). For the outermost tail, extreme value theory (a generalized Pareto distribution, Keles, Hadzi-Mishev and Paraschiv) if the Johnson SU tails are too thin.
- **Not done**: weighting spike hours higher without the false alarms as criterion; foundation models as members; data that cost money (EXAA, futures, bid curves).

### Where the user steps in

| When | What | Why |
|---|---|---|
| now | register at ENTSO-E (done: the user has the token since 2026-12-21); store the token as the environment variable `ENTSOE_API_KEY` on the laptop (Colab does not need it: it gets the downloaded files, not the API); never in the chat or the repository | A2 needs it, and B waits for A2 |
| now | store the user name and password of the ENTSO-E account as the environment variables `ENTSOE_USERNAME` and `ENTSOE_PASSWORD` (user level, like the token), then restart VS Code; never in the chat or the repository (done 2026-12-21) | the outages as known at 12:00 on D-1 come from the File Library, which does not accept the token |
| after A3 | confirm the exception of the information set for the Swiss price (done 2026-12-21: allowed, as long as it is normally known at 12:00) | it changes the rules |
| at the end of every stage | decide on the proposals; commit and push | a stage is closed only with the decision of the user |
| before every long local run | the go-ahead (with a live log) | it is the user's laptop |
| A6 (done 2026-12-22), C3 (prepared 2026-12-23), then C4 and C5 | upload once the data files that are not in the repository to a Drive folder (`fuel.parquet` for the configs of v3; `smard_2026-12-20.parquet`, `fuel_2026-12-20.parquet`, `entsoe_2026-12-20.parquet`, `entsoe-outages_2026-12-20.parquet` for `data_v4`; about 23 MB, not the download cache); run the Colab cells (GPU), which copy them to `data/raw/` and link `logs/` to Drive, and send their output | the GPU runs |
| D4 | conflicts between the MAE and the spike criterion | rule |
| E2 | the go for the single test | it can only be run once |

### Colab runs of phase 4

Push the code first. The data files of `data_v4` lie in `MyDrive/spotforecast/data/` (A6); the setup cell copies them to `data/raw/` and links `logs/` to `MyDrive/spotforecast/logs/`, so an interrupted run continues from the forecasts saved there. Run the setup again after every disconnection (GPU runtime: Runtime → Change runtime type → T4 GPU):

```python
import os
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/spotforecast'
REPO = '/content/day-ahead-price-forecast'
if not os.path.exists(REPO):
    !git clone -q https://github.com/Tjard-Kleine/day-ahead-price-forecast.git {REPO}
%cd {REPO}
!git pull -q
!pip install -q -e ".[dev]"
!cp {DRIVE}/data/*.parquet data/raw/
!mkdir -p {DRIVE}/logs && rm -rf logs && ln -s {DRIVE}/logs logs
!python -m pytest tests/test_nbeatsx.py tests/test_variants.py -q
```

C3, the first screen (done 2026-12-23, with the defect of the input scaling):

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_variants_v4 2>&1 | tee -a logs/nbeatsx_variants_v4.log
```

C3, the screen with the corrected scaling (14 variants with 3 seeds, about 15 to 30 minutes); send back the output from "point variants, each against the reference" on:

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_screen_v4 2>&1 | tee -a logs/nbeatsx_screen_v4.log
```

Then the diagnosis of the corrected reference (`scripts/diagnose_nbeatsx.py`, about 10 minutes): the best step of every fit, the mean of 3 and of 10 seeds, the training without early stopping, the quantiles per quarter, and the walk-forward with monthly retraining; send back the whole output:

```python
!python -u scripts/diagnose_nbeatsx.py --config nbeatsx_c3 2>&1 | tee -a logs/diagnose_nbeatsx.log
```

C3, the second round (after the rule of every seed like with like; about 20 to 30 minutes). The first line takes the decision of the corrected screen again from its saved forecasts with the new rule (seconds):

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_screen_v4 2>&1 | tail -4
!python -u scripts/model_variants.py --study nbeatsx_round2_v4 2>&1 | tee -a logs/nbeatsx_round2_v4.log
```

C4, the retraining interval of NBEATSx (about 45 minutes monthly, then about 3 hours weekly; if Colab disconnects or the GPU quota ends, run it again later, it continues from the forecasts saved on Drive); send back the output from "probabilistic variants" on:

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_interval_v4 2>&1 | tee -a logs/nbeatsx_interval_v4.log
```

C5, NBEATSx retrained weekly on the warm-up year (done 2026-12-25; about 90 minutes; first, it is needed in any case):

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_interval_v4 --only week --start 2023-03-27 --end 2024-04-01 2>&1 | tee -a logs/nbeatsx_c5_warmup.log
```

Then the QRA on its median against its quantiles (done 2026-12-25: the quantiles of the network stay, and the asinh QRA goes to D; minutes; the month and the week come from the saved forecasts); send back the output from "probabilistic variants" on:

```python
!python -u scripts/model_variants.py --study nbeatsx_interval_v4 2>&1 | tee -a logs/nbeatsx_interval_v4_qra.log
```

Then the year before the warm-up year, for the QRA of the warm-up year (about 90 minutes; needed, because the asinh QRA goes to D; started 2026-12-25):

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study nbeatsx_interval_v4 --only week --start 2022-03-28 --end 2023-03-27 2>&1 | tee -a logs/nbeatsx_c5_2022.log
```

Finally download the folder `MyDrive/spotforecast/logs/backtest/nbeatsx_interval_v4/` (a few MB) to `logs/backtest/nbeatsx_interval_v4/` on the laptop, for the combination of D.

E2, the test (decided by the user on 2026-12-26). First upload the four files of the new snapshot (`data/raw/smard_2026-12-26.parquet`, `fuel_2026-12-26.parquet`, `entsoe_2026-12-26.parquet`, `entsoe-outages_2026-12-26.parquet`, about 25 MB) to `MyDrive/spotforecast/data/`, push the code, then run the setup cell above. NBEATSx over the test, retrained every week from Monday 31 March 2025 (about 2.5 to 3 hours; if Colab disconnects, run the setup and this cell again, it continues):

```python
import torch; assert torch.cuda.is_available(), "no GPU runtime, the usage limit of Colab is probably reached"
!python -u scripts/model_variants.py --study test_v4_nbeatsx --only week --start 2025-03-31 2>&1 | tee -a logs/test_v4_nbeatsx.log
```

Then the check that the network on the new data is the frozen one: the first day of its first week is the last day of the validation year, in the cache of C4 (send back the line; a small difference is possible on the GPU):

```python
import numpy as np
new = np.load('logs/backtest/test_v4_nbeatsx/week/seed1/2025-03-31.npz')['pred'][0]
old = np.load('logs/backtest/nbeatsx_interval_v4/week/seed1/2025-03-31.npz')['pred'][0]
print('max abs difference on 31 March 2025:', float(np.abs(new - old).max()))
```

Then model v3 on the live days (LightGBM, Ridge and the LSTM, refitted on 29 October, 1 November and 1 December; minutes):

```python
!python -u scripts/v3_walk_forward.py --config lstm_v3_live --lgbm lgbm_v3_live --split live --end 2026-12-25 --final --models lgbm ridge lstm 2>&1 | tee -a logs/v3_live.log
```

Finally download `MyDrive/spotforecast/logs/backtest/test_v4_nbeatsx/` to `logs/backtest/test_v4_nbeatsx/`, and `MyDrive/spotforecast/logs/walk_forward/live_month/` with `live_month.csv` to `logs/walk_forward/` on the laptop.

### Compute (estimates; A6 measures NBEATSx)

| Run | Where | Estimate |
|---|---|---|
| LightGBM, one fit | laptop | about 4 seconds |
| B1 forward selection | laptop | 1 to 2 hours (measured: 73 minutes for 34 sets with 3 seeds) |
| B2 target transformations, LightGBM and LEAR, monthly | laptop | about 1 hour (measured: 60 minutes) |
| B3 grid with one seed, finalists with three | laptop | about 3.3 hours plus 0.1 to 3.5 hours (measured: 3.5 seconds per fit, 10 seconds per refit of the window average; the grid and the reference 3.7 hours, the finalists 3.9 hours next to C1 and C2, with up to three more processes) |
| LEAR, walk-forward over one year, daily, four windows | laptop, one core | under an hour (measured in C2: about 2 hours per variant next to B3 and C1; 35 minutes in four processes) |
| C1 screen of LightGBM, monthly, 3 seeds per point variant | laptop | measured: 3 to 13 minutes per point variant, 35 to 70 minutes per quantile variant with one seed (23 models per refit) |
| QRA, re-estimated every day over one year | laptop | measured: 3.5 to 4.5 minutes |
| C1 combination in the setting of B3 (63 leaves, linear trees; 3 seeds over the validation year, daily window average) | laptop, four processes | measured: about 0.85 minutes per day and process, about 4 hours |
| C3 screen of NBEATSx on the fixed split, 14 variants with 3 seeds | Colab GPU (T4) | about 15 to 30 minutes (54 fits of 10 to 30 seconds) |
| C5 warm-up year of LightGBM and LEAR (April 2023 to March 2024; LEAR from March 2022) | laptop, nine processes | measured: 2 hours 43 minutes (point LightGBM daily, 3 seeds, one quarter per process), 70 minutes (quantile LightGBM), 28 to 40 minutes per quarter of LEAR |
| NBEATSx, one fit | laptop CPU / Colab GPU (T4) | 68 to 78 seconds / 10 to 11 seconds (measured, A6; paper: 75 to 82 seconds on an RTX 2080) |
| NBEATSx, 3 seeds over two years: monthly / weekly / daily | laptop CPU / Colab GPU (T4), from the measured fits | about 1.5 / 6.5 / 45 hours / about 0.2 / 1 / 7 hours |
| D2 blocks of LightGBM (7 lengths, window average), weekly, 3 seeds, 28 March 2022 to March 2025 | laptop, three processes | measured: 40 seconds per refit alone, 85 to 110 seconds in three processes; 4 hours 15 minutes (2026-12-25) |

Free Colab has a GPU quota (reached once in phase 3): long runs go in blocks and continue where they stopped. With the measured 10 to 11 seconds per fit, weekly retraining takes about an hour and even daily full refits about 7 GPU hours for 3 seeds over two years (in blocks); whether C4 tests daily full refits instead of only warm starts is decided at C4.

### Open decisions of the user

1. The test design of E2 (decided by the user on 2026-12-26: test now, not after three months): the live days from 29 October 2026 to the last day of a new download (about eight weeks, untouched) as the clean test, and the seen period April 2025 to 28 October 2026 with the note (model v3 was tested there, its errors shaped the plan of phase 4, but no setting of v4 was chosen on it); evaluated once, with Diebold-Mariano against v3. Later live days can be added without any change of the model. NBEATSx runs on Colab (about 2.5 to 3 hours), LightGBM on the laptop.
2. The exception for the Swiss price, after A3 (decided 2026-12-21: allowed).
3. The optional training on several markets (C3e): it needs the ENTSO-E data of four more zones.
4. The flag of the spike criterion at `margin` in B1 (decided 2026-12-22: the group stays).
5. The asinh in B2 (decided 2026-12-22: the level stays for the point forecasts; the asinh is tested again for the quantile models in C).
6. B3 (decided 2026-12-23: the daily window average for LightGBM, with the flag of 12 more false alarms and 12 more spikes hit at the same extreme error). Stage B is closed.
7. C1 (left to my recommendation on 2026-12-23; result the same day): the combination of 63 leaves and linear trees, tested once in the setting of B3, fails (+0.31), so the point LightGBM keeps the settings of v3; the probabilistic LightGBM is the QRA on the daily point LightGBM (CRPS 9.09), the quantile LightGBM is dropped; the asinh QRA on LightGBM goes to D as a candidate member for the tails (decided by the user on 2026-12-23).
8. C2 (decided 2026-12-23): LEAR with the gas and CO₂ price; QRA on the price level; the asinh QRA goes to D as a candidate member for the tails.
9. C3 (decided 2026-12-23): NBEATSx v4 is the quantile output with the window average, the learning rate 3e-4 and the random early-stopping days; its median is its point forecast.
10. C4 (decided 2026-12-25): NBEATSx retrained every week (+0.26 CRPS, 3 quarters, flag: 6 more false alarms at a lower extreme MAE); the QRA on its median tested against its own quantiles as in C1. Result 2026-12-25: the quantiles of the network stay, as both QRA fail the rule. The asinh QRA on NBEATSx goes to D as a candidate member for the tails, by the precedent of C1 and C2 (decided by the user on 2026-12-25).
11. D1 and D3 (decided by the user on 2026-12-25, as proposed): the design of the online combination and the method of the event probabilities; the order of the rest of D: D0, then D2, then D4 with all candidates at once.
12. D2 (decided by the user on 2026-12-25, as proposed): THieF on LightGBM first; one block model per block length, retrained every week; W from the out-of-sample errors of the 364 days before, shrunk; the hours with the daily mean before all levels.
13. D4 (decided by the user on 2026-12-25): the decision is taken from the studies and what we know of the models, not by a threshold fixed in advance; several solutions are tried and the best is used. Put into practice (my wording, the user can object): the candidates are ordered from the simplest to the most elaborate (fewer models live, fewer steps), and each replaces the choice before it if it is better on the main measure (MAE for the point forecast, CRPS for the quantiles, Brier score for an event) and significantly so (Diebold-Mariano, p < 0.05); otherwise the simpler one wins the tie. With many candidates on one validation year, a difference that is not significant would be chosen by chance. A candidate that is clearly worse on the extreme hours (the second criterion; the user named the spikes the most important prices) or at the outer quantiles is shown to the user before it is taken. The live test (E2) is the honest check of the choice.
14. D4, the point forecast (decided by the user on 2026-12-25): the size of the error on the extreme prices decides, not the number of spikes hit; fewer hits are acceptable if the error on the spikes is not larger. Put into practice (proposed and confirmed the same day; `extreme_guard` in `configs/final_v4.toml`): the MAE stays the main measure (decision 13), and a point forecast must in addition not be significantly worse on the hours of a spike or of a negative price, against the choice before it and against the first candidate; significantly worse means that the 95 % interval of the change of the MAE on those hours, from a bootstrap over the days, lies above zero. The fixed tolerance of +1 €/MWh on the extreme MAE is replaced by it, because on 94 spike hours it is mostly noise; hits and false alarms are only reported, because a hit flips at the threshold. Result: every direct combination fails it (the BOA of LightGBM and NBEATSx, MAE −0.22: spike hours +4.6 [+1.8, +7.0]); the hours split (LightGBM where the quantiles reach an extreme, the BOA elsewhere; confirmed by the user as a candidate the same day) passes it and is chosen (MAE 11.42); the quantiles are not affected.
