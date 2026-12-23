"""The time of one complete fit of NBEATSx (ROADMAP.md, section "Model v4", A6), which sets the budget of the NBEATSx
runs: trained on the days before the validation year, evaluated on its first month. On Colab with a GPU:

    python scripts/time_nbeatsx.py --config lgbm_b1
    python scripts/time_nbeatsx.py --config lgbm_b1 --output quantiles --steps 200
"""
import argparse

import numpy as np
import pandas as pd
import torch

from spotforecast.backtest import load_days
from spotforecast.config import load_config, load_data_config
from spotforecast.models.nbeatsx import NBeatsXConfig, NBeatsXModel


def main():
    parser = argparse.ArgumentParser(description="The time of one complete fit of NBEATSx.")
    parser.add_argument("--config", default="lgbm_b1", help="the inputs; the NBEATSx settings are the defaults")
    parser.add_argument("--output", default="point", choices=["point", "quantiles", "jsu"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, help="at most this many steps, default: NBeatsXConfig.max_steps")
    args = parser.parse_args()

    config = load_config(args.config)
    start = pd.Timestamp(load_data_config(config)["preprocessing"]["valid_cutoff_datetime"][:10])
    data = load_days(config, str((start + pd.DateOffset(months=1)).date()))
    train_days, test_days = data.days < start, data.days >= start
    settings = {"max_steps": args.steps} if args.steps else {}
    model = NBeatsXModel(data.features, data.targets,
                         NBeatsXConfig(backcast=min(168, config["forecast_history"]), output=args.output,
                                       device=args.device, **settings))
    device = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else f"CPU, {torch.get_num_threads()} threads"
    print(f"NBEATSx ({args.output}) on {args.config}: {train_days.sum()} training days, {device}", flush=True)
    fitted = model.fit(data.X[train_days], data.Y[train_days])
    steps_run = fitted.history[-1][0]
    predicted = np.asarray(model.predict(fitted, data.X[test_days], data.Y[test_days]))
    point = predicted if predicted.ndim == 2 else predicted[:, :, list(model.quantiles).index(0.5)]
    mae = float(np.abs(point - data.Y[test_days][:, :, 0]).mean())
    parameters = sum(_p.numel() for _p in fitted.network.parameters())
    print(f"{parameters / 1e6:.2f} M parameters; {steps_run} steps run (best step {fitted.steps}, early stopping "
          f"after {model.config.patience} evaluations without progress); {fitted.seconds:.0f} s for the fit, "
          f"{1000 * fitted.seconds / steps_run:.1f} ms per step (with the evaluations); MAE {mae:.2f} EUR/MWh on "
          f"{test_days.sum()} days from {start.date()}", flush=True)
    for interval, refits in [("month", 12), ("week", 52), ("day", 365)]:
        print(f"  one year with a refit every {interval}: {refits * fitted.seconds / 3600:.1f} h per seed", flush=True)


if __name__ == "__main__":
    main()
