# Notebooks

The analyses of models v1 to v3, one folder per model version. They are kept with their outputs, so they can be read
here without running them. They were written with the code of their time, which the clean-up of phase 4 removed from
the main branch; to run them again, check out the tag `phase-3` (`git checkout phase-3`), which holds that code and
the folders as they were.

| Notebook | Content |
|---|---|
| `v1/02_sanity_checks.ipynb` | checks of the pipeline of model v1 (windows, scaling, leakage) |
| `v1/03_results.ipynb` | the test quarter of model v1, hour by hour, per weekday and price level |
| `v2/04_sanity_checks_v2.ipynb` | the same checks for the SMARD data of model v2 |
| `v3/05_results_v3.ipynb` | the test period of model v3: errors, bias, extreme hours, hard days |
| `v3/06_compare_v2_v3.ipynb` | models v2 and v3 with the figures of `03_results` |
| `v3/07_explain_v3.ipynb` | what model v3 learned: input groups, merit order, the level, the spike hours |

The reports of the tests are in `reports/v1/` to `reports/v3/`.
