# Data

## Getting the data

Only the SMARD data of phases 2 and 3 (`raw/smard.parquet`) is in the repository. Everything else is downloaded by one
script into `raw/`, by the file names that a data config lists in `path`:

```bash
python scripts/download_data.py                     # the files of configs/data_v4.toml (model v4) that are missing
python scripts/download_data.py --config data_v3    # those of model v3: the fuel prices next to raw/smard.parquet
python scripts/download_data.py --date 2027-02-01   # a new snapshot until that day, e.g. for live forecasts
```

| File | Source | Account |
|---|---|---|
| `smard_<date>.parquet` | SMARD.de | none |
| `fuel_<date>.parquet` | Yahoo Finance (TTF gas), EEX (CO₂ auctions) | none |
| `entsoe_<date>.parquet` | ENTSO-E API: forecasts of the neighbours, installed capacities | security token |
| `entsoe-outages_<date>.parquet` | ENTSO-E File Library: outages as known at 12:00 on D-1 | user name and password |

ENTSO-E needs a free account on the [Transparency Platform](https://transparency.entsoe.eu). Access to the API is
requested by e-mail to the platform team, as its API guide describes; afterwards the security token is generated in
the account settings. The script reads the token and the account from the environment
variables `ENTSOE_API_KEY`, `ENTSOE_USERNAME` and `ENTSOE_PASSWORD`; if one is missing it asks for it, the token and the
password without showing the input. The input is used only by that run and never saved or printed; pressing Enter
without input skips the ENTSO-E files. Every download is cached in `raw/<source>/`, so an interrupted run continues
where it stopped; the first download of the outages takes several hours (one large file per month since 2018). The
fuel prices and the ENTSO-E data are for personal use only (see below), so they are never part of the repository.

## SMARD data (phase 2): `raw/smard.parquet`

Hourly data of the German electricity market from [SMARD.de](https://www.smard.de), the market data platform of the
Bundesnetzagentur. The market data is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): it may be shared, combined and changed with the attribution
**Bundesnetzagentur | SMARD.de** ([Datennutzung](https://www.smard.de/home/datennutzung)).

Downloaded by `python scripts/download_data.py` (`raw/smard_<date>.parquet`, from October 2018 to that day); a later
download only fetches the new weeks.

- **Rows:** one per hour, column `Date` in German local time (`Europe/Berlin`), the start of the hour, from 1 October
  2018 (the start of the bidding zone Germany/Luxembourg) to the last hour in which every column has a value.
- **Units:** generation, load, forecasts and exchanges in MWh per hour, i.e. the mean power in MW; prices in EUR/MWh;
  capacities in MW.
- **Pipeline:** `configs/data_smard.toml`, the base of the data configs `data_v3` and `data_v4`.

### Columns and what is known at the forecast time

The forecast for day D is made at 12:00 on D-1. "History" means the value may be used up to the end of D-1, "shift
12 h" that only values until about 12:00 on D-1 are known (in the pipeline: `<column>_lag12`), "day D" that it may
also be an input of the forecast day.

| Column | Meaning | SMARD id, region | Known at 12:00 on D-1 |
|---|---|---|---|
| `Spot` | day-ahead price Germany/Luxembourg, **the target** | 4169, DE-LU | history (set on D-2) |
| `conso` | realised load (Netzlast) | 410, DE | shift 12 h |
| `onshore wind`, `offshore wind`, `solar` | realised generation | 4067, 1225, 4068, DE | shift 12 h |
| `biomass`, `hydro`, `other renewable` | realised generation | 4066, 1226, 1228, DE | shift 12 h |
| `nuclear`, `brown coal`, `black coal`, `natural gas`, `other conventional` | realised generation | 1224, 1223, 4069, 4071, 1227, DE | shift 12 h |
| `pumped storage`, `pumped storage consumption` | generation and consumption of pumped storage | 4070, 4387, DE | shift 12 h |
| `forecast load`, `forecast residual load` | day-ahead forecasts of the transmission system operators | 411, 4362, DE | history and day D |
| `forecast onshore wind`, `forecast offshore wind`, `forecast solar` | day-ahead forecasts | 123, 3791, 125, DE | history and day D |
| `AT forecast load`, `AT forecast onshore wind`, `AT forecast solar` | day-ahead forecasts for Austria | 411, 123, 125, AT | history and day D |
| `price AT`, `price BE`, `price CH`, `price CZ`, `price DK1`, `price DK2`, `price FR`, `price NL`, `price NO2`, `price PL`, `price SE4` | day-ahead prices of the neighbouring bidding zones | 4170, 4996, 259, 261, 252, 253, 254, 256, 4997, 257, 258, DE-LU | history (same auction as `Spot`, so **never day D**); `price CH` also day D (see the note) |
| `net export` | commercial net export of Germany/Luxembourg (negative: import) | 4629, DE-LU | shift 12 h |
| `net export AT` ... `net export SE4` | commercial net export per border: export + import | export and import series per border, DE-LU | shift 12 h |
| `onshore wind capacity`, `offshore wind capacity`, `solar capacity` | installed capacity, one value per year | 186, 4076, 188, DE | history and day D |

Computed in the pipeline (`src/spotforecast/data/features.py`): `residual load` = `conso` − wind − `solar` (the SMARD
definition, identical to its own series), the calendar (`saturday`, `sunday`, `holiday`) and shifted columns
(`<column>_lag<hours>`).

### Notes

- **Checked against the course data** of phase 1 (November and December 2024): the price is identical, the load
  practically identical; generation correlates with 0.9999 to 1.0 but has small level differences (gas about 1 GW on
  average, probably later revisions). Use one source for a model, do not mix them.
- **Forecasts** are real forecasts with real errors, e.g. a mean of 3.5 GW for the residual load and 1.3 GW for onshore
  wind (November and December 2024). Their exact publication time on D-1 should be checked; if it is after 12:00, the
  report has to say so.
- **Quarter hours:** since 1 October 2025 the day-ahead auction sets quarter-hour prices. `Spot` stays hourly: SMARD's
  hourly price is the mean of the four quarter hours (checked for a week in November 2025).
- **26 June 2024:** a technical failure at EPEX SPOT partially decoupled the German market from the European market
  coupling. SMARD has normal prices on that day (mean 103 EUR/MWh, almost the same as Austria); the course data of
  phase 1 has the decoupled prices up to 2326 EUR/MWh. Most likely there were two prices, that of the decoupled EPEX
  SPOT auction and that of the market coupling; SMARD has the latter. No `exclude_days` is needed for the SMARD data.
- **Swiss price of day D:** Switzerland is not part of the European market coupling. Its own day-ahead auction at
  EPEX SPOT closes at 11:00 on D-1 and publishes from 11:10, the same since at least 2011 (EPEX trading brochures
  2021 and 2024, EEX transparency glossary, a Nord Pool notice of 2011); since delivery day 4 November 2025 it has
  quarter hours, SMARD's hourly price is their mean. So `price CH` of day D is known at the forecast time and may be an
  input of day D (`EARLY_PRICES` in `src/spotforecast/data/smard.py`; the leakage tests allow it and no other
  neighbour price). On rare days the results come late (26 June 2024: 14:22, after a failure at EPEX SPOT); the
  backtest uses the price anyway, a live forecast takes the Swiss prices of D-1 when those of D are missing at 12:00.
- **Nuclear:** the last plants went offline on 15 April 2023; SMARD has no values after that, the column is 0.
- **Capacities** are yearly values, carried forward until the next year.
- **Not on SMARD:** weather, fuel prices (gas, coal, CO₂), load and generation of the neighbouring countries
  (ENTSO-E Transparency Platform).

## Fuel prices (phase 3): `raw/fuel.parquet`

`python scripts/download_data.py --config data_v3` downloads daily fuel prices and writes them hourly, row by row like
`raw/smard.parquet` (`configs/data_v3.toml` joins both files on `Date`). The file is **not part of the repository**: the
terms of the sources do not clearly allow to redistribute the data, so everyone downloads it with the script. The raw
downloads are kept in `raw/fuel/`.

| Column | Meaning | Source | Known at 12:00 on D-1 |
|---|---|---|---|
| `gas price` | settlement of the Dutch TTF natural gas front-month future, EUR/MWh | Yahoo Finance, ticker `TTF=F`, from January 2018, for personal use | shift 12 h: the settlement of D-2 |
| `CO2 price` | clearing price of the EU emission allowance (EUA) primary market auctions, mean of the auctions of a day, EUR/tCO2 | EEX, EUA Primary Market Auction Reports, from 2012 | shift 12 h: the last auction before D-1 |

- **Timing:** a gas settlement is set in the evening of its trading day, an auction result at about 11:00. To be safe,
  every hour holds the last price of an *earlier* calendar day, forward-filled over weekends and holidays; shifted by
  12 hours a model sees at 12:00 on D-1 the settlement of D-2 and the auction of D-2 or earlier.
- **TTF instead of the German hub THE:** TTF is the European reference with a free daily history from 2018; the German
  price follows it closely. THE publishes its own daily reference price (VTP-Index) only from October 2021.
- **Coal** is left out: there is no free daily source, and gas and CO₂ set the marginal price most of the time. The
  coal future API2 CIF ARA on Yahoo Finance (`MTF=F`) ends on 26 December 2025 (checked on 2026-12-21).
- **Stale prices:** the command stops when a price ends more than 7 days (gas) or 25 days (CO₂, the auctions pause
  around the turn of the year) before the last hour, instead of carrying the last value forward.
- **Yahoo is not always complete:** on 2 November 2026 it returned only the last day of the TTF history. Every
  download is therefore kept in `raw/fuel/` and combined with the earlier ones, and the command stops instead of writing
  missing hours. On a machine without earlier downloads (e.g. Colab) copy a complete `raw/fuel.parquet` instead; the
  same file everywhere also keeps all models on the same data.
- The quarterly means show the driver of the price rise of 2026: the gas price doubled from 30 to 46 EUR/MWh
  (2025) to 63 (third quarter of 2026) and 85 (October 2026).

## ENTSO-E data (phase 4): `raw/entsoe_<date>.parquet`

`python scripts/download_data.py` downloads data of the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu)
and writes it hourly, row by row like the SMARD file of the same data config: the forecasts and capacities into
`raw/entsoe_<date>.parquet`, the outages into `raw/entsoe-outages_<date>.parquet`. The files and the download cache
`raw/entsoe/cache/` are **not part of the repository**: the platform needs a personal account and its terms of reuse are
not clear enough to redistribute the data.

- **Access:** the forecasts and capacities come from the RESTful API with the security token of the account in the
  environment variable `ENTSOE_API_KEY`; the outages come from the File Library, which needs the user name and password
  of the account in `ENTSOE_USERNAME` and `ENTSOE_PASSWORD`. None of them is ever printed or saved.
- **Cache:** every request is cached; a chunk counts as final when it was fetched at least 7 days after its end, so a
  later run fetches only what is new or was still open.

| Columns | Meaning | Document | Known at 12:00 on D-1 |
|---|---|---|---|
| `<zone> forecast load`, `<zone> forecast wind`, `<zone> forecast solar` for FR, NL, BE, AT, CH, CZ, PL, DK1 | day-ahead forecasts of the neighbouring zones, MW (wind: onshore plus offshore) | A65, A69 (process A01) | history and day D (see the note) |
| `<zone> installed <fuel>`, `<zone> installed dispatchable` for DE and FR | installed capacity per fuel group at the start of the year, MW; dispatchable: all but wind, solar and storage | A68 (process A33) | history and day D |
| `<zone> unavailable <fuel>`, `<zone> unavailable dispatchable` for DE and FR | unavailable capacity of generation and production units, planned and forced, MW, as it was known at 12:00 on D-1 | File Library, `UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1` and `ProductionAndGenerationUnits_r3.1` | day D, by construction |

The fuel groups: nuclear, lignite, hard coal, gas (also coal-derived gas), oil, biomass, hydro, pumped storage, storage,
other, wind, solar.

- **Outages as they were known:** a message about the outage of a unit is revised again and again (in November 2024
  about 2000 German messages, three quarters of them with several versions). For every delivery day D the version in
  force is the last one published until 12:00 on D-1; a cancelled or withdrawn version means no outage. The
  unavailable capacity of a unit in an hour is, for one message,

  $$u_h = \sum_{\text{periods } p} \left(P^{\text{installed}} - P^{\text{available}}_p\right) \cdot \frac{|p \cap h|}{1\,\text{h}},$$

  summed per fuel group over the units. The API returns only the latest version of a message, so the history is reconstructed from
  the monthly files of the File Library: the file of a month holds the time slices in that month of every version of
  every message, each version with its publication time (`VersionPublicationTimestamp`, not the export time
  `UpdateTime`). The files carry no installed capacity; it comes from the master data of the units, the value valid at
  the start of the slice. German units are listed under the bidding zone or under one of the four control areas, never
  under both, so all five areas are read. A plant is reported either as a production unit or by its generation units;
  a production-unit message is left out in a month in which one of its generation units has a message of its own, so
  that no outage counts twice.
- **Several messages about one unit:** many messages exist twice with the same content under two message codes (in
  2019 one for the bidding zone and one for the control area), and operators sometimes open a new message for a unit
  instead of revising the old one. A message gives the capacity that remains available of the unit, so per unit and
  hour the unavailable capacity is the installed minus the smallest availability of the messages in force,

  $$u_h = \max_{\text{messages } m} \sum_{p \in m} \left(P^{\text{installed}} - P^{\text{available}}_p\right) \cdot \frac{|p \cap h|}{1\,\text{h}},$$

  not the sum over the messages (the sum counted 32.6 GW too much on 12 June 2019). The version of a message in force
  is the highest one published until the cutoff: the publication times of two versions are sometimes in the wrong
  order by a second.
- **Check:** with the cutoff after all versions, the same code reproduces the ex-post availability of the dataset of
  Fusar Bassini (Zenodo 15204429, 384 German units, CC BY 4.0) with a correlation of 0.95 to 0.99 per fuel (2019 to
  2024). With the cutoffs 12:00 on D-2, 12:00 on D-1 and 12:00 on D the agreement rises in this order, as it must when
  the columns know only what was published until their cutoff.
- **Forecasts:** like the SMARD forecasts, the API returns the last version of a day-ahead forecast; the wind and solar
  forecasts may be published until 18:00 on D-1 (Regulation 543/2013, article 14), so the version used can be later
  than 12:00. This is a documented limitation of the information set. The forecast files of the File Library do not
  help: they also hold only the last day-ahead value per quarter hour, with the time of the export, not of the
  publication (checked on November 2024).
- **Installed capacity** is the value the operators report for a year; a fuel that a zone no longer reports in a year
  (German nuclear from 2024) is 0 in that year. Germany reports storage only from 2025 (11 GW at once); it is left out
  of the dispatchable capacity so that the sum has no break.
- **Coverage** (download of 2026-12-21): the forecasts have gaps of at most two days (FR, NL, CH, PL, DK1), which the
  preprocessing interpolates. A column with more than half of the hours missing is not written: the Czech wind
  forecast starts only in December 2026. The Polish solar forecast starts on 10 April 2020 and is not offered in
  `configs/data_v4.toml`. The Dutch load forecast is the load net of the solar generation behind the meter and falls
  below 1 GW at noon on sunny weekends. The outage columns have no missing hour; six of them are always 0 (German
  biomass, storage and solar, French lignite, storage and solar: no messages with an installed capacity).

## Course data (phase 1): `raw/energy_ger.parquet`

The dataset of the university course that model v1 was trained and tested on (15-minute values, January 2023 to March
2025, `configs/data.toml` in the tag `phase-3`). It is not part of the repository; its electricity columns come from SMARD, the weather
columns `wind_mean` and `solar_mean` from an unknown source.
