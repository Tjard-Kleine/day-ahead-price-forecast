"""B2 of model v4: the transformations of the target (level, asinh, long-term seasonal component) for the models of a
study config in the walk-forward (spotforecast.studies.transforms). The metrics go to logs/<study>.csv, the forecasts
per period to logs/backtest/<study>/, so an interrupted run continues where it stopped.

    python scripts/transform_target.py --study target_transform_v4    # about 1 hour on the laptop
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.transforms import Study


def main():
    parser = argparse.ArgumentParser(description="The target transformations of B2 in the walk-forward.")
    parser.add_argument("--study", default="target_transform_v4")
    parser.add_argument("--models", nargs="+", help="default: all models of the study config")
    args = parser.parse_args()

    study_config = load_config(args.study)
    study = Study(args.study, study_config)
    for model, spec in study_config["models"].items():
        if args.models is None or model in args.models:
            study.run(model, spec)
    study.summary()


if __name__ == "__main__":
    main()
