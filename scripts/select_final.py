"""Stage D4 of model v4: the candidate solutions for the point forecast and the quantiles, each against the choice
before it; the best is taken if it is significantly better (spotforecast.studies.final_selection). The metrics go to
logs/<study>.csv, the forecasts of the candidates to logs/backtest/<study>/.

    python scripts/select_final.py --study final_v4   # minutes, from the saved forecasts of the members
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.final_selection import FinalSelection


def main():
    parser = argparse.ArgumentParser(description="The choice of the final forecast (stage D4 of model v4).")
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    FinalSelection(args.study, load_config(args.study)).run()


if __name__ == "__main__":
    main()
