import numpy as np
import pandas as pd
import pytest

from spotforecast.config import load_config
from spotforecast.studies.final_selection import COLUMNS, LEVELS
from spotforecast.studies.final_test import (EVENTS, FinalTest, clock_change, joined, missing_periods, report)
from spotforecast.v3.walk_forward import LIVE_START
from spotforecast.v3.walk_forward import periods as v3_periods


def test_the_days_of_the_clock_change_are_known():
    assert clock_change(pd.Timestamp("2025-10-26")) and clock_change(pd.Timestamp("2026-03-29"))
    assert not clock_change(pd.Timestamp("2026-10-29"))


def test_the_forecasts_before_the_test_and_in_it_must_not_overlap():
    before = pd.DataFrame({"day": pd.to_datetime(["2025-03-31"]), "pred": [1.0], "extra": [0.0]})
    test = pd.DataFrame({"day": pd.to_datetime(["2025-04-01"]), "pred": [2.0]})
    assert list(joined(before, test, "m").columns) == ["day", "pred"]
    with pytest.raises(ValueError):
        joined(test, test, "m")


def test_missing_periods_are_found_before_a_variant_would_train(tmp_path, monkeypatch):
    monkeypatch.setattr("spotforecast.studies.final_test.OUTPUT_DIR", tmp_path)
    spec = {"study": "test_v4_lgbm", "variant": "lgbm"}
    missing = missing_periods(spec, "2025-10-25", "2025-10-28")   # 26 October has 25 hours and is skipped
    assert missing == [f"seed{_s}/2025-10-{_d}" for _s in (1, 2, 3) for _d in (25, 27)]
    for seed in (1, 2, 3):
        for day in (25, 27):
            path = tmp_path / "test_v4_lgbm" / "lgbm" / f"seed{seed}" / f"2025-10-{day}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    assert missing_periods(spec, "2025-10-25", "2025-10-28") == []


def test_v3_starts_its_live_days_on_the_first_live_day_and_keeps_its_months():
    live = v3_periods(LIVE_START, pd.Timestamp("2026-12-25"), "month")
    assert live == [(pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-01")),
                    (pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01")),
                    (pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-25"))]
    validation = v3_periods(pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01"), "month")
    assert len(validation) == 12 and validation[0] == (pd.Timestamp("2024-04-01"), pd.Timestamp("2024-05-01"))


def synthetic(days: pd.DatetimeIndex, seed: int=0) -> pd.DataFrame:
    """A test table as FinalTest.with_v3 gives it, with spikes and negative prices."""
    rng = np.random.default_rng(seed)
    n = len(days) * 24
    actual = rng.normal(90, 40, n)
    actual[rng.choice(n, n // 50, replace=False)] = rng.uniform(260, 500, n // 50)
    actual[rng.choice(n, n // 20, replace=False)] = rng.uniform(-40, -1, n // 20)
    pred = actual + rng.normal(0, 12, n)
    table = pd.DataFrame({"day": np.repeat(days.to_numpy(), 24), "hour": np.tile(np.arange(24), len(days)),
                          "actual": actual, "naive": actual + rng.normal(0, 30, n)})
    spread = np.array([norm_quantile(_l) for _l in LEVELS]) * 12.0
    for column, offset in zip(COLUMNS, spread):
        table[column] = pred + offset
    table["pred"], table["lgbm"] = pred, np.where(rng.random(n) < 0.15, pred, pred + 1.0)
    table["v3"] = actual + rng.normal(0, 15, n)
    for event, spec in EVENTS.items():
        happened = actual > spec["above"] if "above" in spec else actual < spec["below"]
        table[f"P {event}"] = np.clip(happened * 0.6 + rng.uniform(0, 0.2, n), 0, 1)
        table[f"climatology {event}"] = happened.mean()
    return table


def norm_quantile(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(level))


def test_the_scores_and_the_report_are_written_for_every_period():
    test = FinalTest("test_v4", load_config("test_v4"))
    days = pd.date_range("2025-04-01", "2026-12-24")
    days = days[~np.array([clock_change(_d) for _d in days])]
    scores = test.score(synthetic(days))
    assert set(scores) == {"live days", "seen period", "whole test"}
    assert scores["live days"]["days"] == 57
    assert scores["whole test"]["days"] == scores["live days"]["days"] + scores["seen period"]["days"]
    s = scores["whole test"]
    assert s["point"]["model v4"]["MAE"] < s["point"]["model v3"]["MAE"] and s["versus"]["DM p"] < 0.01
    assert 0.85 < s["quantiles"]["within the 90 % interval"] < 0.95
    assert s["events"]["spike"]["skill"] > 0 and 0.1 < s["split share"] < 0.2
    assert len(scores["live days"]["by"]) == 3 and len(scores["seen period"]["by"]) == 7   # months and quarters
    rows = test.rows(scores)
    assert len(rows) == 6 and rows["DM p against v3"].notna().sum() == 3
    text = report(scores, test, "abc1234")
    assert "commit abc1234" in text and "(57 days)" in text and "nan" not in text.lower()
