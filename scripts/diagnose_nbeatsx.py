"""A diagnosis of the training of NBEATSx for C3 (ROADMAP.md, section "Model v4"), on the reference settings of a model
config: the best step of every fit (early stopping), how much the mean of 3 and of 10 seeds gains over single seeds,
the training without early stopping, the calibration of the quantile output per quarter, and the walk-forward with
monthly retraining (the drift of the fixed split). Decides nothing; on Colab with a GPU, about 10 minutes:

    python scripts/diagnose_nbeatsx.py --config nbeatsx_c3
    python scripts/diagnose_nbeatsx.py --steps 20   # a test of the code on the CPU
"""
import argparse

import numpy as np

from spotforecast.backtest import load_days, walk_forward
from spotforecast.config import load_config, load_data_config
from spotforecast.studies.variants import nbeatsx_model


def main():
    parser = argparse.ArgumentParser(description="A diagnosis of the training of NBEATSx (C3).")
    parser.add_argument("--config", default="nbeatsx_c3")
    parser.add_argument("--steps", type=int, help="at most this many training steps (a test of the code)")
    args = parser.parse_args()

    config = load_config(args.config)
    preprocessing = load_data_config(config)["preprocessing"]
    start, end = preprocessing["valid_cutoff_datetime"][:10], preprocessing["test_cutoff_datetime"][:10]
    data = load_days(config, end)
    train, test = np.asarray(data.days < start), np.asarray(data.days >= start)
    y = data.Y[test][:, :, 0]
    quarter = np.asarray(data.days[test].to_period("Q").astype(str))
    quarters = sorted(set(quarter))
    by_quarter = lambda e: " ".join(f"{np.abs(e[quarter == _q]).mean():.1f}" for _q in quarters)
    settings = lambda extra: {**extra, **({"max_steps": args.steps, "eval_every": 10} if args.steps else {})}

    def fixed_split(extra: dict, seed: int) -> np.ndarray:
        model = nbeatsx_model({"nbeatsx": settings(extra)}, config, data, seed)
        fitted = model.fit(data.X[train], data.Y[train])
        pred = np.asarray(model.predict(fitted, data.X[test], data.Y[test]))
        median = pred if pred.ndim == 2 else pred[:, :, model.quantiles.index(0.5)]
        e = median - y
        line = (f"  seed {seed}: best step {fitted.steps} of {fitted.history[-1][0]}, {fitted.seconds:.0f} s; "
                f"MAE {np.abs(e).mean():.2f}, bias {e.mean():+.1f}; per quarter {by_quarter(e)}")
        if pred.ndim == 3:
            share = lambda level: " ".join(
                f"{(y[quarter == _q] < pred[quarter == _q][:, :, model.quantiles.index(level)]).mean():.0%}"
                for _q in quarters)
            line += f"; below q0.05 per quarter {share(0.05)}; below q0.95 {share(0.95)}"
        print(line, flush=True)
        return median

    print(f"{args.config}: trained until {start}, evaluated to {end}; MAE per quarter {', '.join(quarters)}", flush=True)
    for name, extra, seeds in [("point, fixed split", {}, range(1, 11)),
                               ("point, fixed split, without early stopping", {"val_days": 0}, range(1, 4)),
                               ("quantiles, fixed split", {"output": "quantiles"}, range(1, 4))]:
        print(name, flush=True)
        medians = [fixed_split(extra, _s) for _s in seeds]
        for k in sorted({3, len(medians)}):
            e = np.mean(medians[:k], axis=0) - y
            print(f"  mean of {k} seeds: MAE {np.abs(e).mean():.2f}, bias {e.mean():+.1f}; per quarter "
                  f"{by_quarter(e)}", flush=True)

    print("point, retrained every month", flush=True)
    medians = []
    for seed in range(1, 4):
        model, steps = nbeatsx_model({"nbeatsx": settings({})}, config, data, seed), []

        def fit(X, Y, w, model=model, steps=steps):
            fitted = model.fit(X, Y, w)
            steps.append(fitted.steps)
            return fitted

        table = walk_forward(data, start, end, "month", fit, model.predict, log=lambda line: None)
        medians.append(table["pred"].to_numpy().reshape(-1, 24))
        e = medians[-1] - y
        print(f"  seed {seed}: best steps {steps}; MAE {np.abs(e).mean():.2f}, per quarter {by_quarter(e)}", flush=True)
    e = np.mean(medians, axis=0) - y
    print(f"  mean of 3 seeds: MAE {np.abs(e).mean():.2f}, bias {e.mean():+.1f}; per quarter {by_quarter(e)}",
          flush=True)


if __name__ == "__main__":
    main()
