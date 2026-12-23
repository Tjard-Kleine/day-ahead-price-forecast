"""B3 of model v4: the weighting of the training days times the retraining interval, as a grid on LightGBM with the
finalists confirmed with three seeds (spotforecast.studies.retraining). The metrics go to logs/<study>.csv, the
forecasts per period to logs/backtest/<study>/, so an interrupted run continues where it stopped.

    python scripts/retraining.py --study retraining_v4    # several hours on the laptop
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.retraining import Study


def main():
    parser = argparse.ArgumentParser(description="Weighting of the training days x retraining interval (B3).")
    parser.add_argument("--study", default="retraining_v4")
    args = parser.parse_args()

    study = Study(args.study, load_config(args.study))
    study.summary(study.run())


if __name__ == "__main__":
    main()
