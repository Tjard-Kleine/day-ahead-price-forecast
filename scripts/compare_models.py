"""Stage D0 of model v4: the models under equal conditions (inputs of B, retrained every month) and in their best form
(their own training of stage C), and what each model's own training adds (spotforecast.studies.comparison). The
metrics go to logs/<study>.csv.

    python scripts/compare_models.py --study comparison_v4   # a minute, from the saved forecasts
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.comparison import ComparisonStudy


def main():
    parser = argparse.ArgumentParser(description="Two comparisons of the models (stage D0 of model v4).")
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    ComparisonStudy(args.study, load_config(args.study)).run()


if __name__ == "__main__":
    main()
