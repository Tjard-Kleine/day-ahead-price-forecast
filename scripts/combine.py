"""Stage D1 of model v4: the online combination of the members of stage C over the two years of C5, the weights
warmed up on the first year and scored on the validation year (spotforecast.studies.combination). The metrics go to
logs/<study>.csv, the combined forecasts to logs/backtest/<study>/.

    python scripts/combine.py --study combination_v4   # minutes, on the laptop
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.combination import CombinationStudy


def main():
    parser = argparse.ArgumentParser(description="The online combination of the members (stage D1 of model v4).")
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    CombinationStudy(args.study, load_config(args.study)).run()


if __name__ == "__main__":
    main()
