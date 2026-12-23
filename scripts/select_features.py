"""B1 of model v4: forward and backward selection of the feature groups of a selection config in the walk-forward
(spotforecast.studies.selection). Every evaluated set is saved in logs/<selection>.csv, every forecast in
logs/backtest/<selection>/, so an interrupted run continues where it stopped.

    python scripts/select_features.py --selection feature_selection_v4             # about 1.5 hours on the laptop
    python scripts/select_features.py --selection feature_selection_v4 --summary   # only the saved results
"""
import argparse

import pandas as pd

from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.data.features import add_feature_groups
from spotforecast.studies.selection import Evaluator, select


def main():
    parser = argparse.ArgumentParser(description="Forward selection of feature groups in the walk-forward (B1).")
    parser.add_argument("--selection", default="feature_selection_v4")
    parser.add_argument("--summary", action="store_true", help="only show the selection from the saved results")
    args = parser.parse_args()

    selection = load_config(args.selection)
    results_path = PROJECT_ROOT / "logs" / f"{args.selection}.csv"
    evaluate = Evaluator(args.selection, selection, results_path, evaluate_new=not args.summary)
    candidates = [_g for _g in selection["groups"] if _g not in selection["base_groups"]]
    chosen, steps = select(evaluate, selection["base_groups"], candidates, selection["min_gain"],
                           selection["min_better_quarters"])

    print(f"\nSteps (a group needs at least {selection['min_gain']} EUR/MWh and {selection['min_better_quarters']} "
          f"better quarters; \"discuss\": the second criterion of the rules):")
    print(pd.DataFrame(steps).round(2).to_string(index=False) if steps else "  none: the base stays")
    features, targets = add_feature_groups(selection["base_features"], selection["base_targets"], selection["groups"],
                                           chosen)
    print(f"\nSelected groups: {', '.join(chosen) or 'none'}\nfeatures = {features}\ntargets = {targets}")
    print(f"\nAll {len(evaluate.results)} evaluated sets in {results_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
