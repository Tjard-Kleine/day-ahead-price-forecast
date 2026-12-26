"""Stage D2 of model v4: the hourly LightGBM reconciled with forecasts of the means of blocks of 2 to 24 hours
(THieF; spotforecast.studies.reconciliation). The metrics go to logs/<study>.csv, the reconciled forecasts to
logs/backtest/<study>/.

    python scripts/reconcile.py --study reconciliation_v4                    # the whole study
    python scripts/reconcile.py --study reconciliation_v4 --blocks --seed 2  # only the block forecasts of one seed
        [--start 2022-03-28 --end 2025-04-01]                                # (one process of a split run)
"""
import argparse

from spotforecast.config import load_config
from spotforecast.studies.reconciliation import ReconciliationStudy, precompute


def main():
    parser = argparse.ArgumentParser(description="Temporal hierarchy forecasting (stage D2 of model v4).")
    parser.add_argument("--study", required=True)
    parser.add_argument("--blocks", action="store_true", help="only compute the block forecasts of one seed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    study = load_config(args.study)
    if args.blocks:
        if args.seed is None:
            parser.error("--blocks needs --seed")
        precompute(args.study, args.seed, args.start or study["source_start"], args.end or study["end"], study)
    else:
        ReconciliationStudy(args.study, study).run()


if __name__ == "__main__":
    main()
