# Literature: approaches for day-ahead price forecasting and how they fit this project

Model v3 (phase 3 of [ROADMAP.md](../ROADMAP.md)) forecasts the German day-ahead price with an MAE of 13.5 EUR/MWh on
the test period, April 2025 to October 2026. The analysis of its test forecasts shows where this error comes from:

- the 12 % of the hours with prices below 0 or above 200 EUR/MWh cause 25 % of the error; the other hours have an MAE
  of 11.5;
- the daily mean level of the forecast is off by 9.1 EUR/MWh on average, the shape within the day by 11.5;
- extreme prices are pulled towards the middle (notebook `05_results_v3.ipynb`, section 6), and LightGBM falls
  behind a rising price level (section 2).

This page collects approaches from the literature that address these points: what they are reported to achieve, and
whether and why they would fit here. The numbers are those of the cited papers; where only the abstract was read, this
is marked.

## 1. Where the project stands: the open benchmark

Lago, Marcjasz, De Schutter and Weron (2021) proposed an open benchmark for day-ahead price forecasting with five
markets and two state-of-the-art methods, LEAR (a LASSO-estimated autoregressive model, one model per hour,
recalibrated every day) and a DNN (a feed-forward network for all 24 hours, with hyperparameter search). The errors are
reported relative to a seasonal naive forecast (the prices of one week before on Monday, Saturday and Sunday, of the
day before otherwise), as rMAE. For the German market (2016 and 2017) the corrected values of the erratum are:

| Method | rMAE | MAE, EUR/MWh |
|---|---|---|
| DNN, ensemble | 0.374 | 3.41 |
| LEAR, ensemble | 0.395 | 3.61 |
| best single DNN | 0.394 | 3.59 |
| best single LEAR | 0.431 | 3.93 |

Model v3 has an rMAE of 0.446 against the same kind of seasonal naive forecast (LightGBM 0.486, the LSTM 0.493,
Ridge 0.531). The periods differ: 2025 and 2026 have many negative prices, a price rise and the quarter-hourly
auction, and the rMAE only partly corrects for a harder period. Still, the gap of about 0.05 to 0.07 corresponds to an
MAE of about 11 to 12 instead of 13.5 on the test period: this is what the best methods of the benchmark reach with
inputs of the same kind (day-ahead forecasts of load and renewable generation) and without fuel prices.

## 2. Explaining what the models learn

**Trebbien et al. (2023, Energy and AI)** fit gradient boosted trees to German day-ahead prices and explain them with
SHAP values. Load, wind and solar are the central drivers, wind affects the price more than solar, fuel prices matter
"in a nontrivial manner", and large generation ramps go with high prices, which the authors attribute to the limited
flexibility of nuclear and lignite plants. They also note that SHAP values give only a limited basis for causal
conclusions.

*Fit:* this is the method of the explanation notebook `07_explain_v3.ipynb` (SHAP values of LightGBM), on a model
with the same kind of inputs. Their finding about ramps suggests an input that the models do not have explicitly: the
change of the forecast residual load from hour to hour.

## 3. Price spikes and negative prices

### Why a point forecast misses spikes

A model trained on the squared error forecasts the conditional mean of the price given its inputs, a model trained on
the absolute error the conditional median. When the inputs say that a spike is possible but not certain, both lie far
below the spike: a spike of 600 EUR/MWh with a probability of 30 % on top of a normal price of 150 has a conditional
mean of 285 and a median of 150. A point forecast can only hit a spike when the inputs make it nearly certain. Two
consequences:

- methods that lower the weight of spikes in training (e.g. the transformations below) may lower the average error
  and still forecast the spikes worse; they have to be judged on the spike hours separately, not only by the MAE;
- the information that matters for a market participant is the *risk* of a spike, which a point forecast cannot
  express. The two following approaches forecast it directly.

### Probability of extreme prices

**Hagfors et al. (2016, Quantitative Finance)** model the probability of extremely high and of negative prices in the
German day-ahead market with logit models on fundamental variables. Positive spikes are related to high demand, low
supply and high prices on the previous days and occur mainly in the morning and afternoon peaks; negative prices have
different drivers, above all high wind generation with low demand. They conclude that such probability models suit the
risk management of market participants (read in the abstract).

*Fit:* a second model next to the point forecast, e.g. LightGBM as a classifier for "price above 250 EUR/MWh" and
"price below 0" in every hour, with the inputs of model v3. It forecasts exactly the hours that matter most without
diluting the point forecast, and is cheap to train. It is evaluated with the Brier score and a reliability diagram
(does "30 %" happen in 30 % of the cases?).

### Distributional forecasts

**Marcjasz, Narajewski, Weron and Ziel (2023, distributional neural networks)** give a neural network a probability
layer: it outputs the parameters of a distribution, normal (2 parameters) or Johnson's SU (4 parameters, with skewness
and heavy tails), instead of a single price. On German day-ahead prices this significantly outperforms LEAR and DNNs
combined with quantile regression averaging, and the authors argue that the higher moments matter for volatile prices
(read in the abstract).

*Fit:* the most principled answer to the spike question. The LSTM of model v3 would output the four parameters of a
Johnson's SU distribution per hour and be trained on its log-likelihood; quantiles (e.g. "with 10 % above 400") and
spike probabilities follow from it, and its median stays a point forecast. It needs a new output layer and loss, and
evaluation with the pinball loss or CRPS.

### Variance stabilizing transformations

**Uniejewski, Weron and Ziel (2018)** compare transformations of the prices before the model is fitted, among them
the area hyperbolic sine, asinh, which is nearly linear around zero (so negative prices are no problem, unlike the
logarithm) and compresses spikes logarithmically. **Uniejewski (2025, arXiv 2511.13603)** studies them on Germany,
Spain and France from 2015 to 2024: they reduce the errors by up to 14.6 % for LEAR and 8.7 % for a neural network
(NARX), "especially valuable in volatile regimes"; a parametrized asinh beats the standard one, and averaging over
transformations reduces the errors by up to 17.7 % (read in the abstract; no results for the spike hours are given
there). A back-transformation of the forecasts is needed, which is biased for a nonlinear transformation.

*Fit:* a likely gain for the average, above all for the linear member, but in direct conflict with forecasting spikes
(see above): to be tested with the error on the spike hours as a second criterion.

### Negative prices and forecast errors

An industry analysis reported by pv magazine (May 2026) finds 17.1 % negative hours in the German day-ahead market in
April 2026; in 80 % of the negative solar hours and 83 % of the negative wind hours the actual generation stayed below
its day-ahead forecast, which points to curtailment during oversupply. This is no peer-reviewed study, but it shows
that negative prices depend on how much renewable generation is curtailed, which the forecasts do not contain.

## 4. A moving price level

**Averaging over calibration windows.** Hubicka, Marcjasz and Weron (2019, IEEE Transactions on Sustainable Energy)
show that averaging the forecasts of models fitted on windows of different lengths (28 to 728 days) beats even the
best single window chosen in hindsight, and that a mix of short and long windows works best; Serafin, Uniejewski and
Weron (2019) extend this to predictive distributions.
*Fit:* models v2 and v3 are always fitted on all days since 2018, including the gas crisis of 2022; a model on the
last few months adapts to a new level within weeks, a model on all days stays stable. This addresses the level error of
9.1 EUR/MWh and the bias of LightGBM in 2026, and is cheap for LightGBM.

**Online learning and adaptive combination.** A 2026 study (arXiv 2601.02856) combines linear and nonlinear
feed-forward networks, warm-starts their training in each step instead of fitting from scratch, and combines the
forecasts with Bernstein Online Aggregation (BOA), whose weights adapt to the recent errors of every member; it
reports 14 to 17 % lower MAE than state-of-the-art benchmarks in a six-year study on major European markets (read in
the abstract).
*Fit:* model v3 combines LightGBM and the LSTM with fixed equal weights; in 2026 LightGBM drifted for months while the
LSTM kept the level. Weights that follow the recent errors would have shifted towards the LSTM. Warm starts would make
daily updates of the LSTM affordable.

**A data-driven merit order.** Ghelasi and Ziel (2026, Energy Economics) estimate the parameters of a fundamental merit
order model (plant efficiencies, bidding behaviour, available capacities) from historical data; on the German
day-ahead market it outperforms both classic fundamental models and state-of-the-art machine learning, and it stays
interpretable: marginal technologies, fuel switches (read in the abstract).
*Fit:* the structural answer to the level problem: the price follows the cost of the marginal plant, i.e. the fuel and
CO2 prices times the plant parameters, so a new gas price moves the level by construction instead of by examples the
trees have seen. It needs capacities and availabilities per technology (ENTSO-E) and is the largest of these steps.

A study of recurrent networks with linear structures (arXiv 2512.04690) reports that the fuel inputs mattered most
during the 2022 crisis and that hybrid specifications outperform single models in all years (read in the abstract).

## 5. Architectures

**NBEATSx** (Olivares, Challu, Marcjasz, Weron and Dubrawski, 2023, International Journal of Forecasting) extends the
NBEATS network by exogenous variables; on the five datasets of the benchmark above it reaches state-of-the-art accuracy,
up to 5 % better than established statistical and machine learning methods, and it can decompose its forecast into
interpretable components.
*Fit:* a candidate to replace the LSTM, tested on exactly the benchmark that model v3 is compared with; implementations
exist (e.g. Nixtla's neuralforecast).

**LEAR** (Lago et al., 2021): the linear method of the benchmark, a LASSO per hour with the prices of the last days, the
exogenous forecasts and daily recalibration. *Fit:* the linear member of a combination instead of Ridge (rMAE 0.531).

## 6. LEAR and NBEATSx in detail: recalibration, ensembles and combination

Checked in the full texts of Lago et al. (2021) and Olivares et al. (2023):

**LEAR.** Inputs: the 24 prices of each of the days D-1, D-2, D-3 and D-7, two exogenous day-ahead forecasts for day D
and the same forecasts of D-1 and D-7, and a day-of-week dummy, 247 candidate features in all; the prices are
transformed with asinh; one LASSO per hour, its penalty chosen on every recalibration day by LARS with the in-sample AIC.
It is **recalibrated daily**, and **the LEAR ensemble is the mean of four calibration windows: 8 weeks, 12 weeks,
3 years and 4 years**. Daily recalibration and the averaging of short and long windows are therefore part of the
method, not additions to it; the short windows adapt to a new price level within weeks, which is the weakness of
model v3 found in `07_explain_v3.ipynb`. One recalibration took 19 seconds on a CPU (NBEATSx paper, Nord Pool data).

**DNN of the benchmark.** A feed-forward network with 24 outputs and the same candidate features, features and
hyperparameters chosen once by a tree Parzen estimator; the weights are **recalibrated daily** on a window of four years;
the ensemble is the mean of four networks from separate searches.

**NBEATSx.** A backcast of 168 hours of the price and the exogenous day-ahead forecasts (for Germany: load, wind and
solar), which enter either linearly as basis functions (interpretable configuration, NBEATSx-I) or through a temporal
convolution encoder (generic, NBEATSx-G). It is **recalibrated before every daily forecast** with all data until then;
the ensemble is the mean of four models (two sampling schemes of the training windows times two early-stopping sets).
On the German dataset the NBEATSx-I ensemble reaches an MAE of 3.31 (rMAE 0.41) in its paper; the corrected values of the
benchmark are 3.41 for the DNN ensemble and 3.61 for the LEAR ensemble, so NBEATSx is a few per cent better than the DNN
and about 8 % better than LEAR (the baselines in the NBEATSx paper itself differ slightly from the corrected benchmark).
**Cost**: one recalibration took 75 to 82 seconds on an RTX 2080 GPU, about 50 % more than the DNN; daily recalibration
of a four-model ensemble over a year is therefore about 30 GPU hours, too much for a free Colab account. Warm starts
(continuing the training of the day before instead of starting again, as in arXiv 2601.02856) or a weekly
recalibration are the practical compromises; their cost in accuracy has to be measured on the validation year.

**Combining models with changing weights.** Bernstein Online Aggregation (BOA) gives each member a weight that follows
its recent errors. **CRPS learning** (Berrisch and Ziel, Journal of Econometrics 2023; multivariate version for the 24
hourly prices of a day, International Journal of Forecasting 2024) lets the weights vary over time *and over the
quantiles* of probabilistic forecasts, because "some forecasts are better at the center while others do better in the
tails"; on day-ahead prices it is significantly better than equal weights in the CRPS. This matches what notebook 07
found: LightGBM is better in the spike hours, the LSTM keeps the level. A study of day-ahead bidding (Nitka and Weron
2023) found more accurate forecasts with CRPS learning but no extra profit that covers its cost. Weights that depend on
observable conditions (e.g. the forecast residual load or the volatility of the last days) through a meta-model were
not found for electricity prices; in general forecasting this is feature-based model averaging (FFORMA, Montero-Manso
et al. 2020). It would be an own experiment, to be compared with BOA.

## 7. What follows for this project

Ordered by what they address and by effort:

1. **Explain the models** (`07_explain_v3.ipynb`): what drives the forecasts, the level and the spike hours. It shows
   which of the following points matter most.
2. **Forecast the risk of extreme prices**: a probability model for spikes and negative prices next to the point
   forecast (Hagfors et al.), or a distributional output of the LSTM (Marcjasz et al.). This targets the hours that
   matter most instead of the average.
3. **Adapt to a moving level**: average over calibration windows and combine LightGBM and the LSTM with adaptive
   weights (BOA). This targets the level error.
4. **Variance stabilizing transformation**: only together with the error on the spike hours as a second criterion.
5. **Information about scarcity**: power plant outages and the forecasts of the neighbouring countries (ENTSO-E), the
   day-ahead gas price of the German hub; and with them the data-driven merit order.
6. **Architectures from the benchmark**: NBEATSx instead of the LSTM, LEAR instead of Ridge.

Every new model would again be decided on the validation year with the walk-forward of phase 3; the test period has
been used, so its final check would be forecasts made live from a fixed date on.

The plan of phase 4 is the section "Model v4" of [ROADMAP.md](../ROADMAP.md) (stages A to E); section 8 adds the findings of December 2026.

## 8. Further findings for data, training and evaluation (December 2026)

Searched on 2026-12-20 for what could help the training of phase 4; mostly the abstracts were read. Where each point
goes is listed in the section "Model v4" of ROADMAP.md.

### Evaluating extremes

**Lerch, Thorarinsdottir, Ravazzolo and Gneiting (2017, Statistical Science)**: when forecasts are judged only on the
cases in which an extreme happened, forecasting extremes all the time becomes the best strategy ("forecaster's
dilemma"). For forecasts with a distribution they recommend proper weighted scoring rules, such as the
threshold-weighted CRPS.
*Fit:* the spike criterion of phase 4 (the MAE on the hours with prices above 250 or below 0 EUR/MWh) is conditioned on
the outcome, so it is always reported with the false alarms; probabilistic forecasts are judged with the CRPS and the
Brier score of the events.

### Information known before 12:00 on D-1

- **The Swiss price of day D.** The Swiss day-ahead auction is not part of the coupled European auction: its order
  book closes at 11:00, its results are published from 11:10 (EPEX trading brochure), while the European auction closes
  at 12:00. **Mascarenhas, De Blauwe, Amelin and Kazmi (2025, preprint)** add the prices of markets with an earlier
  gate closure, among them Switzerland, and report 22 % (Belgium) and 9 % (SE3) more accurate forecasts, also in
  extreme conditions. **Ziel, Steinert and Husmann (2015)** found the price of the EXAA auction (10:15, then the same
  German-Austrian zone) alone to be the best forecast of the EPEX price; the EXAA data are sold by the Vienna Stock
  Exchange. *Own check on the training and validation data:* on the validation year the Swiss price of day D alone has
  an MAE of 23.8 EUR/MWh (the German price of D-1: 31.2) and a correlation of 0.71; in the German hours above 250
  EUR/MWh it is 201 on average against 379, in the negative hours it stays positive. It carries the level of the day,
  hardly the spikes.
- **A corrected load forecast.** **Möbius and Watermeyer** (Energy Systems; arXiv 2302.11017) show that the day-ahead
  load forecast of the German grid operators has systematic, autocorrelated errors; a simple time-series model of
  these errors improves it, and the price forecasts of a dispatch model improve by almost 15 % in the MSE of the
  high-price hours (2016 to 2019).
- **Outages.** Studies of REMIT outage messages find their effect mainly on intraday prices (about 1.4 EUR/MWh per GW
  announced, EPEX 2015/16, read in an abstract); a study that adds outages to a German day-ahead model and measures the
  gain was not found. A dataset of the hourly available capacity of 384 German units, 2015 to 2024, from ENTSO-E and
  EEX with real-time and ex-post columns (Zenodo 15204429), can check our own reconstruction; analyses of the ENTSO-E
  outage data report gaps and inconsistencies.
- **Marginal costs.** No study was found that gives a model the marginal cost of a gas plant as an input; the
  data-driven merit order of Ghelasi and Ziel (section 4) is the full version of the idea.

### Weighting and selecting the training days

- **Forget factors.** Hirsch, Berrisch and Ziel (online distributional regression, German day-ahead prices, arXiv
  2407.08750) weight the observations exponentially; their variants correspond to an effective memory of 1 to 4
  years (the results per factor were not read).
- **Similar days and change points.** Serafin and Nitka (2025, arXiv 2510.15011) choose the calibration sample by the
  similarity of the explanatory variables (nearest neighbours, weighted least squares), with fuel and CO2 prices among
  the inputs; Nasiadka, Nitka and Weron (2022) start the calibration window at the last change point. The choice of the
  sample matters most at structural breaks (read in the abstracts).
- **Retraining interval.** No direct comparison of daily and weekly retraining of networks was found; recent
  distributional and quantile networks on German prices are retrained weekly to save compute (NBMLSS, QNBM below), the
  benchmark retrains daily.

### Decomposition and reconciliation

- **Long-term seasonal component.** Nowotarski and Weron (2016) split the price into a slowly moving component and the
  rest and model them separately; with networks, committees then beat the linear models, single networks do not
  (Marcjasz, Uniejewski and Weron 2019, IJF). **Chęć, Uniejewski and Weron (2025, Journal of Commodity Markets)**
  extrapolate the component into day D with a first forecast: the RMSE of autoregressive and LASSO models falls by 3 to
  15 % over five years of German and Spanish data, the energy crisis included (read in the abstract). In phase 3 an
  anchor to the price of D-1 did not help LightGBM, so this is also tested with LEAR.
- **Temporal hierarchies.** **Lipiecki, Bilińska, Kourentzes and Weron (2025, THieF)** forecast the means of blocks of
  2 to 24 hours as well and reconcile them with the hourly forecasts: the hourly forecasts improve by 1.2 to 5.5 %,
  the daily mean by 2.0 to 13.4 %, for all model classes, on German and Spanish data.

### Networks

- **Basis networks with distributions and quantiles.** NBMLSS (Brusaferri, Ramin and Ballarino 2024) and QNBM (2025)
  are networks in the style of NBEATS with a distributional and a quantile output; on day-ahead prices of Germany and
  other markets they are as accurate as distributional networks and show how each input shapes the forecast.
- **One network for all hours** is significantly more accurate than one per hour (Marcjasz, Lago and Weron 2020, five
  markets); NBEATSx already works this way.
- **Ensembles.** NBEATSx averages four models (two sampling schemes times two early-stopping sets), the DNN of the
  benchmark four networks from separate hyperparameter searches; Lebedev, Das, Pappert and Schlüter (2025, German data)
  find that distributional networks gain in point and probabilistic accuracy when model uncertainty is included.
- **Several markets.** Lago, De Ridder, Vrancx and De Schutter (2018): with the data of France the Belgian forecasts
  improved from 15.7 to 12.5 % sMAPE; transfer learning over four markets helped (2020); in MetaGrid (2026, US markets)
  leaving out the pretraining on other markets costs 0.67 $/MWh; Elashhab et al. (2026, Germany 2024): NHITS and
  NBEATSx do well with little data.
- **Reversible instance normalization** (Kim et al. 2022) normalizes each input window by its own statistics; no study
  on prices was found, and on an electricity dataset it raised the error of a linear model strongly (2025). The anchor
  of the LSTM is the variant that worked here.
- **Data augmentation** with generative models lowered the MAE on Belgian and Dutch prices by 2.2 to 3.4 % (Demir,
  Mincev, Kok and Paterakis 2021): small for its effort.
- **Foundation models** (Chronos, TimesFM, Moirai and others) were on par with, not better than, simple seasonal models
  on the 2024 prices of Germany and four neighbours (Hornek et al. 2025); a 2026 benchmark finds them competitive but
  not consistently better than methods made for price forecasting.

### Probabilities of events

**Wessel et al. (2026, arXiv 2610.10076)**: a distributional network for German day-ahead prices was not calibrated
for negative prices; recalibrating the predicted distributions for the outcomes of interest made the probabilities of
negative prices much better at almost no cost in accuracy (read in the abstract). **Keles, Hadzi-Mishev and Paraschiv**
(Journal of Energy Markets) fit a generalized Pareto distribution to the tails of German spot price changes and obtain
accurate extreme quantiles: an option if the tails of a Johnson SU distribution are too thin.

### Not available

Futures (Steinert and Ziel 2019: Phelix futures improve forecasts 1 to 28 days ahead), the EXAA prices and the
aggregated bid curves of the exchanges (Koechlin, Bovera and Secchi 2025: forecasting the curves beats forecasting the
price on the Italian market) need data that cost money.

## Sources

- J. Lago, G. Marcjasz, B. De Schutter, R. Weron (2021): Forecasting day-ahead electricity prices: a review of
  state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy.
  [arXiv:2008.08004](https://arxiv.org/abs/2008.08004); erratum with the corrected values for Germany:
  [WORMS/21/12](https://worms.pwr.edu.pl/RePEc/ahh/wpaper/WORMS_21_12.pdf)
- J. Trebbien et al. (2023): Understanding electricity prices beyond the merit order principle using explainable AI.
  Energy and AI. [arXiv:2212.04805](https://arxiv.org/abs/2212.04805)
- L. I. Hagfors et al. (2016): Prediction of extreme price occurrences in the German day-ahead electricity market.
  Quantitative Finance.
  [repository](https://centaur.reading.ac.uk/68987/)
- G. Marcjasz, M. Narajewski, R. Weron, F. Ziel (2023): Distributional neural networks for electricity price
  forecasting. [arXiv:2207.02832](https://arxiv.org/abs/2207.02832)
- B. Uniejewski, R. Weron, F. Ziel (2018): Variance stabilizing transformations for electricity spot price forecasting.
  IEEE Transactions on Power Systems; summary: [EFC17 slides](https://www.efc.pwr.edu.pl/assets/EFC17/Uniejewski_EFC17.pdf)
- B. Uniejewski (2025): Variance stabilizing transformations for electricity price forecasting in periods of increased
  volatility. [arXiv:2511.13603](https://arxiv.org/abs/2511.13603)
- K. Hubicka, G. Marcjasz, R. Weron (2019): A note on averaging day-ahead electricity price forecasts across
  calibration windows. IEEE Transactions on Sustainable Energy. [working paper](https://ideas.repec.org/p/wuu/wpaper/hsc1803.html)
- T. Serafin, B. Uniejewski, R. Weron (2019): Averaging predictive distributions across calibration windows for
  day-ahead electricity price forecasting. Energies. [working paper](https://ideas.repec.org/p/ahh/wpaper/worms1908.html)
- Electricity price forecasting: bridging linear models, neural networks and online learning (2026).
  [arXiv:2601.02856](https://arxiv.org/abs/2601.02856)
- P. Ghelasi, F. Ziel (2026): A data-driven merit order: learning a fundamental electricity price model. Energy
  Economics. [arXiv:2501.02963](https://arxiv.org/abs/2501.02963)
- Recurrent neural networks with linear structures for electricity price forecasting (2025).
  [arXiv:2512.04690](https://arxiv.org/abs/2512.04690)
- K. G. Olivares, C. Challu, G. Marcjasz, R. Weron, A. Dubrawski (2023): Neural basis expansion analysis with exogenous
  variables: forecasting electricity prices with NBEATSx. International Journal of Forecasting.
  [arXiv:2104.05522](https://arxiv.org/abs/2104.05522)
- J. Berrisch, F. Ziel (2023): CRPS learning. Journal of Econometrics; (2024): Multivariate probabilistic CRPS learning
  with an application to day-ahead electricity prices. International Journal of Forecasting.
  [publication page](https://dsee.wiwi.uni-due.de/forschung/publikationen/multivariate-probabilistic-crps-learning-with-an-application-to-day-ahead-electricity-prices-16605/),
  [arXiv:2303.10019](https://arxiv.org/abs/2303.10019)
- K. Nitka, R. Weron (2023): a study of CRPS-learned combinations of predictive distributions for day-ahead bidding.
  Operations Research and Decisions.
  [PDF](https://cejsh.icm.edu.pl/cejsh/element/bwmeta1.element.ojs-doi-10_37190_ord230307/c/articles-27315321.pdf.pdf)
- P. Montero-Manso, G. Athanasopoulos, R. J. Hyndman, T. S. Talagala (2020): FFORMA: feature-based forecast model
  averaging. International Journal of Forecasting.
- ENTSO-E Transparency Platform, how to get a security token for the API:
  [help article](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token)
- pv magazine (8 May 2026): Europe's negative electricity price hours double in Q1 amid renewables surpluses.
  [article](https://www.pv-magazine.com/2026/05/08/europes-negative-electricity-price-hours-double-in-q1-amid-renewables-surpluses-market-imbalances/)

Section 8:

- S. Lerch, T. L. Thorarinsdottir, F. Ravazzolo, T. Gneiting (2017): Forecaster's dilemma: extreme events and forecast
  evaluation. Statistical Science. [Project Euclid](https://www.projecteuclid.org/journals/statistical-science/volume-32/issue-1/Forecasters-Dilemma-Extreme-Events-and-Forecast-Evaluation/10.1214/16-STS588.full)
- EPEX SPOT: trading brochure with the auction times of Switzerland.
  [PDF](https://www.epexspot.com/sites/default/files/download_center_files/21-03-09_Trading%20Brochure.pdf)
- M. M. Mascarenhas, B. De Blauwe, M. Amelin, H. Kazmi (2025): Leveraging asynchronous cross-border market data for
  improved day-ahead electricity price forecasting in European markets. [arXiv:2507.13250](https://arxiv.org/abs/2507.13250)
- F. Ziel, R. Steinert, S. Husmann (2015): Forecasting day ahead electricity spot prices: the impact of the EXAA to
  other European electricity markets. Energy Economics. [arXiv:1501.00818](https://arxiv.org/abs/1501.00818)
- T. Möbius, M. Watermeyer: Enhancing energy system models using better load forecasts. Energy Systems.
  [arXiv:2302.11017](https://arxiv.org/abs/2302.11017)
- Outage messages and intraday prices: [Energy Economics 2020](https://ideas.repec.org/a/eee/eneeco/v89y2020ics0140988320301250.html),
  [IAEE abstract](https://www.iaee.org/en/publications/proceedingsabstractpdf.aspx?id=14222)
- Time series of available capacity of German power generation units (2015-2024).
  [Zenodo 15204429](https://zenodo.org/records/15204429); on the quality of the ENTSO-E outage data:
  [GOR 2022 presentation](https://www.ewl.wiwi.uni-due.de/fileadmin/fileupload/BWL-ENERGIE/GOR22_Spilger_Praesentation.pdf)
- S. Hirsch, J. Berrisch, F. Ziel: Online distributional regression. [arXiv:2407.08750](https://arxiv.org/abs/2407.08750)
- T. Serafin, W. Nitka (2025): Data-driven calibration sample selection and forecast combination in electricity price
  forecasting. [arXiv:2510.15011](https://arxiv.org/abs/2510.15011)
- J. Nasiadka, W. Nitka, R. Weron (2022): Calibration window selection based on change-point detection for forecasting
  electricity prices. [arXiv:2204.00872](https://arxiv.org/abs/2204.00872)
- J. Nowotarski, R. Weron (2016): On the importance of the long-term seasonal component in day-ahead electricity price
  forecasting. Energy Economics. [ADS](https://ui.adsabs.harvard.edu/abs/2016EneEc..57..228N)
- G. Marcjasz, B. Uniejewski, R. Weron (2019): On the importance of the long-term seasonal component in day-ahead
  electricity price forecasting with NARX neural networks. International Journal of Forecasting.
  [RePEc](https://econpapers.repec.org/RePEc:eee:intfor:v:35:y:2019:i:4:p:1520-1532)
- K. Chęć, B. Uniejewski, R. Weron (2025): Extrapolating the long-term seasonal component of electricity prices for
  forecasting in the day-ahead market. Journal of Commodity Markets. [arXiv:2503.02518](https://arxiv.org/abs/2503.02518)
- A. Lipiecki, K. Bilińska, N. Kourentzes, R. Weron (2025): Stealing accuracy: predicting day-ahead electricity prices
  with temporal hierarchy forecasting (THieF). [arXiv:2508.11372](https://arxiv.org/abs/2508.11372)
- A. Brusaferri, D. Ramin, A. Ballarino (2024): NBMLSS. [arXiv:2411.13921](https://arxiv.org/abs/2411.13921);
  (2025): From distributional to quantile neural basis models. [arXiv:2509.14113](https://arxiv.org/abs/2509.14113)
- G. Marcjasz, J. Lago, R. Weron (2020): Neural networks in day-ahead electricity price forecasting: single vs. multiple
  outputs. [arXiv:2008.08006](https://arxiv.org/abs/2008.08006)
- A. Lebedev, A. Das, S. Pappert, S. Schlüter (2025): Analyzing uncertainty quantification in statistical and deep
  learning models for probabilistic electricity price forecasting. [arXiv:2509.19417](https://arxiv.org/abs/2509.19417)
- J. Lago, F. De Ridder, P. Vrancx, B. De Schutter (2018): Forecasting day-ahead electricity prices in Europe: the
  importance of considering market integration. Applied Energy. [arXiv:1708.07061](https://arxiv.org/abs/1708.07061)
- Transfer learning for electricity price forecasting (2020). [arXiv:2007.03762](https://arxiv.org/abs/2007.03762);
  Cross-market meta-learning for electricity price forecasting (2026). [arXiv:2610.17387](https://arxiv.org/abs/2610.17387);
  H. Elashhab et al. (2026): Deep learning for cross-border electricity price forecasting.
  [arXiv:2608.17091](https://arxiv.org/abs/2608.17091)
- T. Kim et al. (2022): Reversible instance normalization. [code](https://github.com/ts-kim/RevIN); a failure on
  electricity data: [arXiv:2510.04667](https://arxiv.org/abs/2510.04667)
- O. Demir, K. Mincev, K. Kok, N. G. Paterakis (2021): Data augmentation for time series regression applied to
  electricity price forecasting. Applied Energy. [RePEc](https://ideas.repec.org/a/eee/appene/v304y2021ics0306261921010527.html)
- T. Hornek et al. (2025): Benchmarking pre-trained time series models for electricity price forecasting.
  [arXiv:2506.08113](https://arxiv.org/abs/2506.08113); Benchmarking time series foundation models for electricity
  price forecasting (ICML 2026). [page](https://icml.cc/virtual/2026/71578)
- J. Wessel et al. (2026): Towards calibrated probabilistic forecasts for events of interest via outcome-conditional
  recalibration. [arXiv:2610.10076](https://arxiv.org/abs/2610.10076)
- D. Keles, R. Hadzi-Mishev, F. Paraschiv: Extreme value theory for heavy tails in electricity prices. Journal of
  Energy Markets. [Risk.net](https://www.risk.net/journal-of-energy-markets/2455973/extreme-value-theory-for-heavy-tails-in-electricity-prices)
- R. Steinert, F. Ziel (2019): Short- to mid-term day-ahead electricity price forecasting using futures. The Energy
  Journal. [arXiv:1801.10583](https://arxiv.org/abs/1801.10583)
- G. Koechlin, F. Bovera, P. Secchi (2025): Day-ahead electricity price forecasting using merit-order curves time
  series. [arXiv:2512.17758](https://arxiv.org/abs/2512.17758)
