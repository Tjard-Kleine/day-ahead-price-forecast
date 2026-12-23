"""Downloads the raw data of a data config into data/raw/, so that the models can be run without the files of the
development, which are not in the repository (data/README.md).

The files are those that the data config names in "path", by their names: smard*.parquet from SMARD.de, fuel*.parquet
with the gas price (Yahoo Finance) and the CO2 price (EEX), entsoe*.parquet with the forecasts of the neighbours and
the installed capacities, entsoe-outages*.parquet with the unavailable power plants as known at 12:00 on the day
before (both ENTSO-E). A file that exists is kept; a date in its name is the last day of its download. With --date the
script makes a new snapshot instead, e.g. for the live test, and prints the "path" line for a data config.

ENTSO-E needs an account (https://transparency.entsoe.eu): the security token of the API for the forecasts and
capacities, user name and password for the outages of the File Library. They are read from the environment variables
ENTSOE_API_KEY, ENTSOE_USERNAME and ENTSOE_PASSWORD; if one is not set, the script asks for it (the token and the
password without showing the input). The input is used only by this run and never written anywhere. Press Enter
without input to skip the ENTSO-E files. SMARD (CC BY 4.0) and the fuel prices need no account; the fuel prices and
the ENTSO-E data are for personal use only.

    python scripts/download_data.py                          # the missing files of configs/data_v4.toml
    python scripts/download_data.py --config data_v3         # those of model v3
    python scripts/download_data.py --date 2027-02-01        # a new snapshot until that day
    python scripts/download_data.py --date 2027-02-01 --sources smard fuel   # only the sources without an account

Downloads are cached in data/raw/<source>/, so an interrupted run continues where it stopped. The first download of
the outages takes several hours (one large file per month since 2018).
"""
import argparse
import getpass
import os
import re
import sys
from pathlib import Path

import pandas as pd

from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.data import entsoe, fuel, smard

SOURCES = ["smard", "fuel", "entsoe", "outages"]
FIRST_DAY = "2018-10-01"  # the start of the price of the bidding zone Germany/Luxembourg
PREFIXES = {"smard": "smard", "fuel": "fuel", "entsoe": "entsoe", "outages": "entsoe-outages"}


def source_of(path: Path) -> str:
    """The source of a raw file by its name."""
    name = path.name
    if name.startswith("entsoe-outages"):
        return "outages"
    for source in ["smard", "fuel", "entsoe"]:
        if name.startswith(source):
            return source
    raise ValueError(f"Unknown source of {path}: the name has to start with one of {', '.join(PREFIXES.values())}")


def last_day(path: Path) -> str:
    match = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
    if match is None:
        raise ValueError(f"{path} has no date in its name, so its last day is unknown; download it with --date")
    return match.group(0)


def ask(variable: str, prompt: str, secret: bool) -> bool:
    """Whether the environment variable is set, after asking for it if it is not (only for this run)."""
    if os.environ.get(variable):
        return True
    if not sys.stdin.isatty():
        return False
    value = (getpass.getpass if secret else input)(prompt).strip()
    if value:
        os.environ[variable] = value
    return bool(value)


def report(path: Path, table: pd.DataFrame):
    missing = table.drop(columns="Date").isna().sum()
    print(f"{len(table)} hours and {table.shape[1] - 1} columns written to {path.relative_to(PROJECT_ROOT)}; "
          f"missing hours: {missing[missing > 0].to_dict() if missing.any() else 'none'}\n", flush=True)


def download(files: dict[str, Path], skip_existing: bool):
    """Downloads the files {source: path} in the order of SOURCES; the others fill the hours of the SMARD file."""
    todo = {_s: _p for _s, _p in files.items() if not (skip_existing and _p.exists())}
    for source, path in files.items():
        if source not in todo:
            print(f"{path.relative_to(PROJECT_ROOT)} exists, kept", flush=True)
    if not todo:
        return
    needs_token = bool({"entsoe"} & set(todo))
    needs_account = "outages" in todo
    if needs_token or needs_account:
        print("ENTSO-E: the input is used only by this run and not saved; Enter without input skips the file.")
    if needs_token and not ask(entsoe.TOKEN_VARIABLE, "ENTSO-E security token (hidden): ", secret=True):
        print(f"skipped without a token: {todo.pop('entsoe').relative_to(PROJECT_ROOT)}", flush=True)
    if needs_account and not (ask(entsoe.USER_VARIABLE, "ENTSO-E user name: ", secret=False)
                              and ask(entsoe.PASSWORD_VARIABLE, "ENTSO-E password (hidden): ", secret=True)):
        print(f"skipped without the account: {todo.pop('outages').relative_to(PROJECT_ROOT)}", flush=True)

    smard_path = files["smard"]
    for source in SOURCES:
        if source not in todo:
            continue
        path = todo[source]
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"--- {source} -> {path.relative_to(PROJECT_ROOT)}", flush=True)
        if source == "smard":
            table = smard.download(FIRST_DAY, last_day(path)).reset_index()
        else:
            if not smard_path.exists():
                raise FileNotFoundError(f"{smard_path} is needed for the hours of {path.name}")
            dates = pd.read_parquet(smard_path, columns=["Date"])["Date"]
            if source == "fuel":
                table = fuel.download(dates)
            else:
                table = entsoe.download(dates, ["outages"] if source == "outages" else ["forecasts", "capacities"])
        table.to_parquet(path)
        report(path, table)


def main():
    parser = argparse.ArgumentParser(description="Downloads the raw data of a data config, or a new snapshot.")
    parser.add_argument("--config", default="data_v4", help="the data config whose files are downloaded")
    parser.add_argument("--date", help="a new snapshot until this day (YYYY-MM-DD) instead of the files of the config")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES, help="with --date: the sources")
    parser.add_argument("--force", action="store_true", help="download the files of the config again")
    args = parser.parse_args()

    if args.date:
        day = pd.Timestamp(args.date).strftime("%Y-%m-%d")
        files = {_s: PROJECT_ROOT / "data" / "raw" / f"{PREFIXES[_s]}_{day}.parquet" for _s in args.sources}
        if "smard" not in files:
            files["smard"] = PROJECT_ROOT / "data" / "raw" / f"smard_{day}.parquet"
        download(files, skip_existing=True)
        names = [f'"{_p.relative_to(PROJECT_ROOT).as_posix()}"' for _s, _p in files.items() if _p.exists()]
        print(f"For a data config (e.g. a copy of configs/{args.config}.toml):\npath = [{', '.join(names)}]")
    else:
        paths = load_config(args.config)["path"]
        files = {}
        for name in [paths] if isinstance(paths, str) else paths:
            path = PROJECT_ROOT / name
            files[source_of(path)] = path
        download(files, skip_existing=not args.force)


if __name__ == "__main__":
    main()
