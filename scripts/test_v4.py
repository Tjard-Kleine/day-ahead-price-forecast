"""Stage E2 of model v4: the single test of the frozen model (spotforecast.studies.final_test). The check reproduces
D4 before the test and scores nothing; the test needs --final and runs once, it refuses when its report exists.

    python scripts/test_v4.py --check            # minutes
    python scripts/test_v4.py --final            # the test: reports/v4/test_results_v4.md
"""
import argparse

from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.studies.final_test import FinalTest


def main():
    parser = argparse.ArgumentParser(description="The single test of model v4 (stage E2).")
    parser.add_argument("--study", default="test_v4")
    parser.add_argument("--check", action="store_true", help="reproduce D4 before the test, score nothing")
    parser.add_argument("--final", action="store_true", help="run the test (once)")
    parser.add_argument("--force", action="store_true", help="run the test again although its report exists")
    args = parser.parse_args()
    study = load_config(args.study)
    test = FinalTest(args.study, study)
    if args.check:
        test.check()
        return
    if not args.final:
        parser.error("the test runs once: give --final (or --check for the check before it)")
    if (PROJECT_ROOT / study["report"]).exists() and not args.force:
        parser.error(f"the test was run, its report is {study['report']}")
    test.run()


if __name__ == "__main__":
    main()
