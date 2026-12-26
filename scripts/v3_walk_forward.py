"""Model v3 in the walk-forward of a period, refitted every month as in live operation (spotforecast.v3.walk_forward):
LightGBM and Ridge locally in a few minutes, the LSTM on Colab with a GPU. The forecasts are saved per period, model
and seed in logs/walk_forward/<split>_<interval>/, so runs on different machines fill the same folder.

    python scripts/v3_walk_forward.py --models lgbm ridge     # the validation year, locally
    python scripts/v3_walk_forward.py --models lstm           # on Colab, 36 LSTM runs
    python scripts/v3_walk_forward.py --config lstm_v3_live --lgbm lgbm_v3_live --split live --end 2026-12-25 --final
                                                              # the live days, against which model v4 is tested
"""
import argparse

from spotforecast.config import load_config
from spotforecast.v3.walk_forward import INTERVALS, run, summary


def main():
    parser = argparse.ArgumentParser(description="Model v3 refitted regularly over a period, as in live operation.")
    parser.add_argument("--config", default="lstm_v3", help="the LSTM config, also for Ridge and the data")
    parser.add_argument("--lgbm", default="lgbm_v3", help="the LightGBM config")
    parser.add_argument("--models", nargs="+", default=["lgbm", "ridge"], choices=["lgbm", "lstm", "ridge"])
    parser.add_argument("--interval", default="month", choices=list(INTERVALS))
    parser.add_argument("--split", default="val", choices=["val", "test", "live"])
    parser.add_argument("--final", action="store_true", help="needed for --split test, which was evaluated once "
                                                             "(reports/v3/test_results_v3.md)")
    parser.add_argument("--epochs", type=int, help="the epochs of the LSTM, default: final_epochs of its config")
    parser.add_argument("--end", help="with --split live: the day after the last live day")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split of model v3 was evaluated once, at the end of phase 3 (reports/v3/)")
    if args.split == "live" and not (args.final and args.end):
        parser.error("the live days are the test of model v4 (E2): --split live needs --final and --end")

    table = run(load_config(args.config), load_config(args.lgbm), args.split, args.interval, args.models, args.epochs,
                args.end)
    if not table.empty:
        print(f"\n{args.split} split, models refitted: {args.interval}; MAE in EUR/MWh (lgbm, lstm: mean of the seeds; "
              f"naive: the prices of day D-1; v3: mean of lgbm and lstm)")
        print(summary(table))


if __name__ == "__main__":
    main()
