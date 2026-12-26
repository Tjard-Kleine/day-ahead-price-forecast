"""Stage D3 of model v4: the probabilities of a price above 250 and below 0 EUR/MWh from quantile forecasts, raw and
recalibrated online, scored on the validation year by the Brier score (spotforecast.studies.events). The scores go to
logs/<study>.csv, the probabilities to logs/backtest/<study>/.

    python scripts/event_probabilities.py --study events_v4   # minutes, on the laptop, after scripts/combine.py
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.events import EventStudy


def main():
    parser = argparse.ArgumentParser(description="Probabilities of price events (stage D3 of model v4).")
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    EventStudy(args.study, load_config(args.study)).run()


if __name__ == "__main__":
    main()
