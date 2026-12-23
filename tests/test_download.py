"""Tests of scripts/download_data.py: every file of the data configs is assigned to its source and its last day, and
no credentials are asked for when the input is not a terminal."""
import importlib.util
from pathlib import Path

import pytest

from spotforecast.config import PROJECT_ROOT, load_config

spec = importlib.util.spec_from_file_location("download_data", PROJECT_ROOT / "scripts" / "download_data.py")
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def test_the_files_of_the_data_configs_have_a_source():
    sources = [download_data.source_of(Path(_p)) for _p in load_config("data_v4")["path"]]
    assert sources == ["smard", "fuel", "entsoe", "outages"]
    assert [download_data.source_of(Path(_p)) for _p in load_config("data_v3")["path"]] == ["smard", "fuel"]
    with pytest.raises(ValueError):
        download_data.source_of(Path("data/raw/weather.parquet"))


def test_the_last_day_is_the_date_in_the_name():
    assert download_data.last_day(Path("data/raw/entsoe-outages_2026-12-20.parquet")) == "2026-12-20"
    with pytest.raises(ValueError):
        download_data.last_day(Path("data/raw/smard.parquet"))


def test_no_credentials_are_asked_without_a_terminal(monkeypatch):
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert not download_data.ask("ENTSOE_API_KEY", "token: ", secret=True)
    monkeypatch.setenv("ENTSOE_API_KEY", "set")
    assert download_data.ask("ENTSOE_API_KEY", "token: ", secret=True)
