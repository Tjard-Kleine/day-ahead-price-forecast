# Day-ahead forecast of the German electricity price

At 12:00 on the day before, the day-ahead auction sets the 24 hourly electricity prices of the next day. This project
forecasts these 24 prices for Germany at that time, with only the information that is known then, and evaluates every
model as it would run live: retrained regularly on the days before, never on the days it forecasts.

**Status.** Model v3, the mean of LightGBM and an LSTM, was evaluated once on 573 test days (April 2025 to October
2026): a mean absolute error of **13.5 €/MWh** ([report](reports/v3/test_results_v3.md)); repeating the prices of the
day before gives 29.0. Model v4 is in development: new data from the ENTSO-E Transparency Platform, LEAR and NBEATSx
next to LightGBM, probabilistic forecasts and their combination. Its test will be the live days from 29 October 2026.
Every step, decision and number is in the working journal [ROADMAP.md](ROADMAP.md).

## The task

- **Forecast time:** 12:00 on day D-1, the closing time of the day-ahead auction.
- **Target:** the 24 hourly prices of day D for the bidding zone Germany/Luxembourg. Since 1 October 2025 the auction
  sets quarter-hourly prices; the hourly price is their mean. The two days per year with a clock change are skipped.
- **Information set:** what is known at 12:00 on D-1. The prices of D-1 (set on D-2); the day-ahead forecasts of load,
  wind and solar for Germany and its neighbours; measured values only until about 12:00 (shifted by 12 hours); the gas
  settlement of D-2 and the last CO₂ auction before D-1; power plant outages as they were published until 12:00 on
  D-1. The prices of the neighbours for day D come from the same auction and are never known; the one exception is
  Switzerland, whose own auction closes at 11:00. One limitation is documented: the wind and solar forecasts of SMARD
  may be versions of up to 18:00. Tests in `tests/` guard against inputs that would be known only later;
  [data/README.md](data/README.md) lists every column and when it is known.

## Evaluation

The data is split in time: training from October 2018 to March 2024, the **validation year** April 2024 to March 2025
(every decision is made here), the test period April 2025 to October 2026 (evaluated once, for model v3), and the live
days from 29 October 2026 (the test of model v4).

- **Walk-forward.** A model is retrained at the start of every period (month, week or day) on all days before it and
  forecasts the days of the period, as in live operation.
- **Error measures.** The mean absolute error (MAE) in €/MWh, per quarter as well, and the second criterion: the error
  in the hours above 250 €/MWh or below 0 €/MWh, always together with the hits and the false alarms of these hours,
  because a model that forecasts spikes more often hits more of them and raises more false alarms.
- **Quantile forecasts.** 23 levels (every 5 % from 5 to 95 % and 1, 2.5, 97.5, 99 %), scored by the pinball loss
  $L_\tau(q, y) = \max\{\tau\,(y - q),\ (\tau - 1)(y - q)\}$ and the CRPS,
  $\text{CRPS} = 2\int_0^1 L_\tau(q_\tau, y)\,d\tau \approx 2\sum_k w_k\,L_{\tau_k}(q_{\tau_k}, y)$, where $w_k$ is the
  share of $[0, 1]$ that level $k$ stands for; for a point forecast the CRPS is the absolute error. The calibration is
  the share of prices below the 5 % and the 95 % quantile.
- **Significance.** The Diebold-Mariano test on the daily MAE (Lago et al. 2021): with $d_t$ the difference of the
  daily MAE of two forecasts, $\bar d / \sqrt{\widehat{\operatorname{Var}}(d)/n}$ is asymptotically standard normal;
  for quantile forecasts the same test on the daily CRPS.
- **Rules.** A new model has to be at least 0.5 €/MWh better; a shared training decision at least 0.1 €/MWh and better
  in 3 of the 4 quarters of the validation year, and the cheaper variant wins a tie. A change that raises the error in
  the extreme hours by more than 1 €/MWh, or lowers it only through more false alarms, is discussed before it is taken.

## Model v3 (tested)

The mean of two models, each the mean of three seeds, both retrained at the start of every month:

- **LightGBM** on one row per day and hour: the prices of the last 168 hours, the last value of every input (among
  them the gas and CO₂ price), and for the hour of day D its forecast residual load and the Austrian load, wind and
  solar forecasts. One model serves all 24 hours.
- **LSTM** over the last 192 hours of price, forecast residual load, gas and CO₂ price; its last state is combined with
  the forecast residual load of day D in a small network. It forecasts the deviation from the last known price and
  trains for 19 epochs (the median best epoch of its validation runs).

Two models with different errors are averaged because the mean of their forecasts has a smaller error than either
when the errors are not perfectly correlated. The analyses are in [notebooks/v3/](notebooks/v3/) (results, and what the
models learned from the merit order).

## Model v4 (in development)

Stage B fixes the shared decisions with LightGBM in the walk-forward over the validation year:

- **Inputs (B1).** A forward and backward selection of feature groups, each group kept only if it passes the rule,
  added three to the inputs of v3: the forecast residual load of six neighbouring zones together, the hourly ramp of
  the German forecast residual load, and the *margin*, the dispatchable capacity left in an hour,
  $m_t = C^{\text{installed}}_t - C^{\text{unavailable}}_t - L^{\text{residual}}_t$, with the outages as known at
  12:00 on D-1. A small or negative margin means that expensive plants or imports set the price.
- **Target (B2).** The price level stays. The asinh transformation lowered the MAE but forecast fewer spikes: a model
  trained on the squared error in the transformed scale forecasts about $E[\operatorname{asinh} P]$, and since sinh is
  convex for high prices, $\sinh(E[\operatorname{asinh} P]) < E[P]$ where the distribution has a long upper tail
  (Jensen's inequality). A quantile has no such bias, $Q_\tau(\sinh Y) = \sinh(Q_\tau(Y))$, so the asinh is tested
  again for the quantile models. Removing the long-term seasonal component (Chęć, Uniejewski and Weron 2025) did not
  help here.
- **Training (B3).** Weights of the training days times the retraining interval (month, week, day). The weights:
  none; recency, a day of age $a$ weighs $(1-\gamma)^{a}$ with $\gamma = 1/(365.25\,m)$ for an effective memory of
  $m$ = 1, 2 or 4 years; the 730 days most similar to day D in gas price and forecast residual load; the mean of models
  trained on the last 1, 2, 4 years and on all days.

Stage C trains each model for itself, with the same rules:

- **Point forecasts.** LightGBM: the loss (squared, absolute or Huber error), linear models in the leaves and a small
  tuning. LEAR (Lago et al. 2021): a LASSO per hour, recalibrated every day on four training windows and averaged over
  them, here with the gas and CO₂ price as inputs.
- **Quantile forecasts.** LightGBM gives one model per level, each trained on the pinball loss of its level and sorted
  afterwards so that the quantiles do not cross. LEAR gives quantiles by quantile regression on its point forecasts
  (QRA): for every hour $h$ and level $\tau$, $q_\tau(D, h) = a_{\tau,h} + b_{\tau,h}\,\hat y_{D,h}$, with $a$ and $b$
  minimizing the pinball loss over the last 364 days, estimated again every day. For a fixed slope $b$ the best
  intercept is the $\tau$-quantile of $y - b\,\hat y$, and the loss left is convex in $b$, so a one-dimensional search
  finds the exact solution of the linear program in milliseconds. The same QRA on the daily point LightGBM gives
  quantiles whose centre follows the daily retraining, for minutes instead of 23 models per refit.
- **NBEATSx** (Olivares et al. 2022), on a GPU, first on a fixed split: trained once on the days until March 2024 and
  evaluated on the validation year. Every variant changes one thing (loss, output, depth and width, dropout, learning
  rate, the early-stopping days, an anchor that subtracts the mean price of day D-1 and adds it back) and is judged
  against the reference; the variants that pass are combined and confirmed together. The quantile output can be
  trained on the mean pinball loss of its levels or on the CRPS directly, $2\sum_k w_k L_{\tau_k}$, where $w_k$ is the
  share of $[0, 1]$ that level $\tau_k$ stands for; the plain mean would overweight the tails, where the levels lie
  closer together. The inputs are normalized by their median and MAD, the covariates then through the asinh: a
  covariate that is zero half of the time, like a solar forecast, has a small MAD, and its peaks would otherwise lie
  a hundred units out. The training kept: one network with the quantile output, averaged like LightGBM over
  networks trained on the last 1, 2, 4 years and on all days, a learning rate of $3\cdot10^{-4}$, and early stopping
  on 56 days drawn at random from the training days instead of the last 56, which would all lie in one season; its
  median is its point forecast, so one network gives both. It is retrained every week. Its own quantiles are
  too narrow; a QRA on its median on the asinh scale is calibrated in the tails, and it joins the combination as a
  further member, since the combination can weight every level on its own.

Stage D first compares the models twice, so that the model and its training are not mixed up: under equal
conditions (the inputs of B, every model retrained every month, the interval every model can afford, and averaged
over training windows as each model does it) and in their best form (the interval, loss and output each model got in
C). The first shows what is due to the model, the difference what its own training adds; the members are taken in
their best form, because that is how they run live.

Then it combines the members online: the forecast of day D is a convex combination of the members per hour $h$ and
level $\tau$, $\tilde q_{\tau}(D, h) = \sum_k w_k\, q_{k,\tau}(D, h)$, with weights learnt from the days before D
(the prices of D-1 are known at 12:00). The weights come from Bernstein Online Aggregation with the gradient trick,
the algorithm of CRPS learning (Berrisch and Ziel 2023): the pinball loss is replaced by its tangent at the
combination, so member $k$ has the regret $r_k = g\,(\tilde q - q_k)$ with $g = \mathbb 1\{y < \tilde q\} - \tau$,
positive when a step towards $k$ would have lowered the loss. With a learning rate per member,
$\eta_k = \min\big(1/(2E_k), \sqrt{\log K / V_k}\big)$ ($E_k$ the largest $|r_k|$ so far, $V_k$ the sum of
$r_k^2$), the regrets are summed with a penalty on their variance, $R_k \leftarrow R_k + r_k - \eta_k r_k^2$, and
$w_k \propto \eta_k e^{\eta_k R_k}$: a member that is better day after day gains weight faster than one that is
better on average by large swings, and through the tangent a single spike cannot move the weights far. The weights
are either one per member for the whole distribution (learnt on the CRPS) or one per level, smoothed over the levels
by a Whittaker smoother (CRPS learning: the tails can come from another member than the centre); per hour or for the
day; with a memory of all days or a forgetting factor. These settings are chosen online too: all of them run side by
side, and each day takes the one with the lowest loss on the days before. The weights start equal a year before the
validation year, which is the only year scored.

Stage D2 tests a temporal hierarchy for the hourly forecast (THieF; Athanasopoulos et al. 2017, for day-ahead
prices Lipiecki, Bilinska, Kourentzes and Weron 2025). The 24 hours of day D and the means of their non-overlapping
blocks of 2, 3, 4, 6, 8, 12 and 24 hours form 60 nodes, each a fixed mean of hours, $p = S\,h$ with the summing matrix
$S$ (the row of a block of $k$ hours holds $1/k$ at its hours). The hours come from the daily LightGBM; one LightGBM
per block length forecasts the block means from the inputs averaged over the block. These base forecasts $\hat p$ do
not add up, so they are reconciled, $\tilde h = (S^\top W^{-1} S)^{-1} S^\top W^{-1} \hat p$ (MinT, Wickramasuriya et
al. 2019), with $W$ the covariance of their errors: the hourly forecast becomes a combination of the forecasts of all
levels, weighted by how large and how correlated their errors were, and a model of the daily mean, which sees the
level of the day with less noise, corrects the level of the hours while they keep the shape of the day. $W$ is
estimated online from the errors of the 364 days before day D, and with 60 nodes its correlations are shrunk towards
zero by the estimated optimal intensity (Schaefer and Strimmer 2005); the trees fit their training days too closely
for in-sample errors. The reconciliation can only help where the block models know something the hours do not: a
block model that forecasts its block mean less accurately than the hourly forecast averaged over the block pulls the
hours towards a worse forecast. That is the case here, at every level, since one LightGBM learns all 24 hours from
24 rows a day, while a block model sees the same inputs averaged and fewer rows; so v4 keeps the hours as they are.

The combined quantiles then give the probabilities of a price above 250 and below 0 €/MWh (D3). The quantiles fix
the distribution function at their levels, $F(q_\tau) = \tau$; between them it is interpolated linearly, beyond the
outermost ones it gets an exponential tail through the two outermost quantiles,
$P(Y > x) = (1-\tau_L)\, e^{-(x - q_L)/s}$ with $s = (q_L - q_{L-1}) / \log\frac{1-\tau_{L-1}}{1-\tau_L}$, so a
threshold beyond the 99 % quantile still gets a probability that falls with its distance. Quantiles that are good on
the CRPS can still give badly calibrated probabilities for a rare event, which lies in one tail; so each probability is
recalibrated for its event, $p' = \sigma(a + b\,\mathrm{logit}\,p)$, with $a$ and $b$ fitted by logistic regression
on the days before (Platt scaling). Platt scaling can only shift and tilt the curve on the logit scale; when the
probabilities are right in the middle and too confident only at the top, an isotonic regression fits better: the
non-decreasing step function of $p$ closest to the observed yes or no in the squared loss (pool adjacent violators),
with more freedom and so more noise when the events are few. The frequency of the events moves from year to year, so
each method is fitted on all days before or only on the last 365, 180 or 90, and method and window are chosen online
like the settings of the combination. The probabilities are scored by the Brier score against the climatology (the
frequency of the event in the same hour over the last year) and against the yes or no of the point forecast.

Stage D4 chooses what runs live. The candidates are one member alone and combinations of more and more members,
ordered from the simplest to the most elaborate, and a candidate replaces the one chosen before it only if it is
better on the main measure (the MAE for the point forecast, the CRPS for the quantiles, the Brier score for an event)
and the Diebold-Mariano test on the daily losses gives $p < 0.05$; otherwise the simpler one stays, since every
member is one more model to retrain and to watch live. The chain compares each candidate only with the one before
it, so small losses could add up unseen on the prices that matter most. A point forecast must therefore also not get
worse on the extreme prices, neither against the choice before it nor against the first candidate: the change of its
MAE on the hours of a spike and on the hours of a negative price gets a 95 % interval from a bootstrap over the days
(the hours of a day are drawn together, since their errors are correlated), and a candidate whose interval lies above
zero is out, however much better its MAE is. The size of the error decides, not the number of spikes hit: whether a
spike counts as hit depends on a threshold that a forecast of 245 or 255 €/MWh falls on either side of. A combination
of point forecasts tends to fail here, because on a spike hour the mean of the members is pulled towards the one that
stays low. So the point forecast can split the hours: one member in the hours in which the chosen quantiles
reach an extreme price (the 99 % quantile above 250 or the 5 % quantile below 0 €/MWh, that is, a spike more likely
than 1 % or a negative price more likely than 5 %), the combination in all others, where the errors of the members
partly cancel. The quantiles are therefore chosen before the point forecast. For the quantiles a loss at the 1 % and 99 % levels against the first candidate is put to a decision. The outermost levels get one more candidate. The weights of the combination are learnt over many
calm days, and a weighted mean of quantiles is pulled towards the members with the shorter tail exactly when the
prices jump; a member with a QRA on the asinh scale stretches its tail with the level of the price, which no fixed
mix of the others reproduces. So the levels 97.5 % and 99 % can be taken from the member with the lowest pinball loss
at them on the warm-up year, and the quantiles are sorted again; this candidate is kept if its CRPS is not
significantly worse, its pinball loss at 99 % is lower and at 1 % not higher. The probabilities of D3 come from the
quantiles chosen here; another source or method is taken only if it is significantly better on the Brier score.
Then the frozen model is tested on the live days (E). The literature
behind each step is collected in [docs/literature.md](docs/literature.md).

## Usage

```bash
conda env create -f environment.yml          # or: pip install -e ".[dev]"
conda activate spotforecast

python scripts/download_data.py              # the raw data of model v4 (asks for the ENTSO-E account, see below)
python -m pytest tests                       # the tests, among them those against leakage
python scripts/backtest.py --config lgbm_b1  # LightGBM of v4 in the walk-forward over the validation year
```

| Script | What it does |
|---|---|
| `scripts/download_data.py` | downloads the raw data of a data config (`--config data_v4`, default) or a new snapshot (`--date`) |
| `scripts/backtest.py` | one model (LightGBM, LEAR, NBEATSx) retrained every month, week or day over the validation year |
| `scripts/select_features.py` | B1: forward and backward selection of feature groups |
| `scripts/transform_target.py` | B2: the transformations of the target |
| `scripts/retraining.py` | B3: weights of the training days × retraining interval |
| `scripts/model_variants.py` | stage C: variants of the training of one model (loss, settings, inputs, quantiles), decided by the rules |
| `scripts/compare_models.py` | D0: the models under equal conditions and in their best form, and what each model's own training adds |
| `scripts/combine.py` | D1: the online combination of the members, warmed up on one year and scored on the next |
| `scripts/reconcile.py` | D2: the hourly LightGBM reconciled with forecasts of the means of blocks of 2 to 24 hours |
| `scripts/event_probabilities.py` | D3: the probabilities of prices above 250 and below 0 €/MWh, recalibrated online |
| `scripts/select_final.py` | D4: the candidates from the simplest to the most elaborate, each kept only if significantly better |
| `scripts/time_nbeatsx.py` | the time of one NBEATSx fit, on a GPU or the CPU |
| `scripts/diagnose_nbeatsx.py` | the training of NBEATSx examined: early stopping, seeds, calibration, retraining |
| `scripts/v3_walk_forward.py` | model v3 refitted every month over the validation year |
| `scripts/v3_final.py` | the test report of model v3, its dry run on the validation year and the export to `models/v3/` |

**Data access.** The SMARD data of phases 2 and 3 is in the repository. SMARD needs no account, nor do the fuel prices
(Yahoo Finance, EEX). The ENTSO-E data needs a free account on the
[Transparency Platform](https://transparency.entsoe.eu): the security token of its API and the user name and password
for its File Library. The download script reads them from the environment variables `ENTSOE_API_KEY`,
`ENTSOE_USERNAME` and `ENTSOE_PASSWORD`, or asks for them without showing the input; they are used only by that run
and never saved. Details in [data/README.md](data/README.md).

Long runs save every period in `logs/`, so an interrupted run continues where it stopped. LightGBM and LEAR run on the
CPU; NBEATSx and the LSTM of v3 are meant for a GPU (e.g. Colab).

## Repository

```
configs/              data configs (data_smard, data_v3, data_v4), model configs (lgbm_v3, lstm_v3, lgbm_b1, lear_b1,
                      lear_c2, nbeatsx_c3, lear_benchmark) and the configs of the studies of stages B to D
src/spotforecast/
    data/             downloads (SMARD, fuel prices, ENTSO-E), preprocessing, derived features, day windows
    models/           LightGBM and Ridge, LightGBM for blocks of hours, LEAR, NBEATSx, quantile regression on point
                      forecasts (QRA), the LSTM of v3
    backtest.py       the walk-forward of v4 and its metrics
    combination.py    the online combination of the members (BOA, CRPS learning)
    reconciliation.py the temporal hierarchy of hours and blocks (THieF)
    events.py         the probabilities of price events from quantiles and their recalibration
    studies/          the studies of stages B to D (feature groups, target, training days and interval, variants,
                      comparison of the models, combination, reconciliation, event probabilities, final choice)
    v3/               model v3: LSTM training, its walk-forward, the test report and the export
scripts/              everything that is run (table above)
tests/                tests of the pipeline, against leakage, and of every model and study
data/                 raw data (only the SMARD file is versioned) and its description
models/v3/            model v3 trained on all days
reports/v1 … v3/      the test reports of models v1 to v3, with figures
notebooks/v1 … v3/    the analyses of models v1 to v3
docs/literature.md    the studies behind the decisions
ROADMAP.md            the working journal: every step, decision and number
```

## History

- **Model v1** (phase 1): an LSTM and Ridge on the dataset of a university course, with measured values of the forecast
  day used as perfect forecasts; tested on the first quarter of 2025 ([report](reports/v1/test_results.md)).
- **Model v2** (phase 2): LightGBM on the public SMARD data with real day-ahead forecasts, trained once
  ([report](reports/v2/test_results_v2.md)).
- **Model v3** (phase 3): the fuel prices as inputs, the mean of LightGBM and the LSTM, retrained every month
  ([report](reports/v3/test_results_v3.md)).

The code of their development (feature selection, tuning, models v1 and v2) was removed from the main branch at the
start of phase 4; the tag [`phase-3`](https://github.com/Tjard-Kleine/day-ahead-price-forecast/tree/phase-3) holds the
repository as it was, with which the notebooks can be run again.

## License and data

The code is licensed under [MIT](LICENSE). The SMARD data is licensed under CC BY 4.0: **Bundesnetzagentur |
SMARD.de**. The fuel prices (Yahoo Finance, EEX) and the ENTSO-E data are for personal use and are not part of the
repository; everyone downloads them with `scripts/download_data.py`.
