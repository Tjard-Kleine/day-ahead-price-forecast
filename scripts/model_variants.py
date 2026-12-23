"""Stage C of model v4: variants of the training of one model (loss, settings, inputs, quantile outputs), each in the
walk-forward over the validation year, decided by the rules (spotforecast.studies.variants). The metrics go to
logs/<study>.csv, the forecasts per period to logs/backtest/<study>/, so an interrupted run continues where it
stopped.

    python scripts/model_variants.py --study lear_variants_v4   # C2, LEAR: several hours on the laptop
    python scripts/model_variants.py --study lgbm_variants_v4   # C1, LightGBM

The days of a walk-forward are independent, so the forecasts of one variant can be computed beforehand in other
processes (--only, optionally only from --start to --end); the study then takes them from the cache:

    python scripts/model_variants.py --study lear_variants_v4 --only lear_fuel
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.variants import Study


def main():
    parser = argparse.ArgumentParser(description="Variants of the training of one model (stage C of model v4).")
    parser.add_argument("--study", required=True)
    parser.add_argument("--only", help="only compute the forecasts of this variant (no decision)")
    parser.add_argument("--start", help="with --only: the first day (default: the validation year)")
    parser.add_argument("--end", help="with --only: the day after the last one (default: the end of the year)")
    args = parser.parse_args()

    study = Study(args.study, load_config(args.study))
    if args.only:
        study.load()
        study.forecast(study.variants[args.only], args.start, args.end)
    else:
        study.summary(study.run())


if __name__ == "__main__":
    main()
