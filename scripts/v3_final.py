"""The single evaluation of model v3 on the test period (done on 2026-11-02, reports/v3/test_results_v3.md) and the
export of its models trained on all days (spotforecast.v3.final). The command only shows the report; the test is run
again only with --force.

    python scripts/v3_final.py --dry-run    # the same procedure on the validation year
    python scripts/v3_final.py              # shows the report of the test
    python scripts/v3_final.py --export     # the models for live forecasts -> models/v3/, on Colab (about 10 minutes)
"""
import argparse

from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.v3.final import RESULTS, export, report
from spotforecast.v3.walk_forward import run


def main():
    parser = argparse.ArgumentParser(description="The single evaluation of model v3 on the test period.")
    parser.add_argument("--dry-run", action="store_true",
                        help="the same procedure on the validation year; nothing is written to reports/")
    parser.add_argument("--force", action="store_true", help="evaluate the test period again although it already was")
    parser.add_argument("--export", action="store_true", help="train model v3 on all days and save it to models/v3/")
    args = parser.parse_args()

    config, lgbm_config = load_config("lstm_v3"), load_config("lgbm_v3")
    if args.export:
        if not RESULTS.exists():
            parser.error("the model is exported after the test, the export trains on the test period")
        export(config, lgbm_config, config["final_epochs"])
        return
    if not args.dry_run and not args.force:
        # the test of model v3 was done once, on 2026-11-02; without --force the command never runs it again, also
        # when the report is missing
        if not RESULTS.exists():
            parser.error(f"{RESULTS.relative_to(PROJECT_ROOT)} is missing (restore it from git); the test period of "
                         "model v3 is evaluated again only with --force")
        print(f"The test period was already evaluated, these are the results of {RESULTS.relative_to(PROJECT_ROOT)}:\n")
        print(RESULTS.read_text(encoding="utf-8"))
        return

    split = "validation year (dry run)" if args.dry_run else "test period"
    table = run(config, lgbm_config, "val" if args.dry_run else "test", "month", ["lgbm", "lstm", "ridge"],
                config["final_epochs"])
    if "v3" not in table:
        raise RuntimeError("Not every month has the forecasts of LightGBM and the LSTM")
    text = report(table, split, config["final_epochs"], args.dry_run)
    print("\n" + text)
    if not args.dry_run:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(text, encoding="utf-8")
        print(f"written to {RESULTS.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
