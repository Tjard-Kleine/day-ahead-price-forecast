"""A model retrained every month, week or day over the validation year, with the metrics of phase 4
(spotforecast.backtest). The forecasts are saved per period in logs/backtest/<name>/, so an interrupted run continues
where it stopped, and the mean over the seeds in logs/backtest/<name>.csv.

    python scripts/backtest.py --config lgbm_b1 --interval month                   # LightGBM, 3 seeds
    python scripts/backtest.py --model lear --config lear_benchmark --interval day  # LEAR as in the benchmark
    python scripts/backtest.py --model nbeatsx --config lear_benchmark --interval month --output quantiles
"""
import argparse

import numpy as np
import pandas as pd
import torch

from spotforecast.backtest import (INTERVALS, OUTPUT_DIR, by_period, lightgbm, load_days, metrics, recency_weights,
                                   walk_forward)
from spotforecast.config import load_config, load_data_config
from spotforecast.models.lear import lear
from spotforecast.models.nbeatsx import NBeatsXConfig, NBeatsXModel


def main():
    parser = argparse.ArgumentParser(description="A model retrained every month, week or day on the validation year, "
                                                 "with the metrics of phase 4.")
    parser.add_argument("--model", default="lgbm", choices=["lgbm", "lear", "nbeatsx"])
    parser.add_argument("--output", default="point", choices=["point", "quantiles", "jsu"], help="NBEATSx only")
    parser.add_argument("--warm-start", action="store_true", help="NBEATSx: continue the model of the last refit")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="NBEATSx only")
    parser.add_argument("--config", default="lgbm_b1")
    parser.add_argument("--interval", default="month", choices=list(INTERVALS))
    parser.add_argument("--memory", type=float, help="recency weights with this effective memory in years")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: the seeds of the config")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = load_data_config(config)
    start = data_config["preprocessing"]["valid_cutoff_datetime"][:10]
    end = data_config["preprocessing"]["test_cutoff_datetime"][:10]
    print(f"Loading the data of {args.config}...", flush=True)
    data = load_days(config, end)
    weights = None if args.memory is None else (lambda days, now: recency_weights(days, now, args.memory))
    name = f"{args.model}_{args.config}_{args.interval}" + ("" if args.memory is None else f"_memory{args.memory:g}")
    if args.model == "nbeatsx":
        name += f"_{args.output}" + ("_warm" if args.warm_start else "")
    tables, quantiles = [], None
    for seed in [0] if args.model == "lear" else (args.seeds or config.get("seeds", [1])):
        print(f"{args.model}, seed {seed}:", flush=True)
        if args.model == "lgbm":
            fit, predict = lightgbm(config.get("params", {}), seed)
        elif args.model == "lear":
            fit, predict = lear(data.features, data.targets)
        else:
            model = NBeatsXModel(data.features, data.targets,
                                 NBeatsXConfig(backcast=min(168, config["forecast_history"]), output=args.output,
                                               seed=seed, device=args.device, **config.get("nbeatsx", {})),
                                 warm_start=args.warm_start)
            fit, predict, quantiles = model.fit, model.predict, model.quantiles
        tables.append(walk_forward(data, start, end, args.interval, fit, predict, weights,
                                   config.get("exclude_days", []), quantiles=quantiles,
                                   cache=OUTPUT_DIR / name / f"seed{seed}", log=lambda line: print(line, flush=True)))
    table = tables[0].copy()
    forecast_columns = ["pred"] + [_c for _c in table if _c.startswith("q") and _c[1:].replace(".", "").isdigit()]
    for column in forecast_columns:
        table[column] = np.mean([_t[column] for _t in tables], axis=0)
    table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    print(f"\n{name}, validation year {start} to {end}" + (f", mean of {len(tables)} seeds:" if args.model != "lear" else ":"))
    print(pd.Series(metrics(table)).round(3).to_string())
    print(by_period(table).round(2).to_string())


if __name__ == "__main__":
    main()
