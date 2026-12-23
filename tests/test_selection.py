"""Tests of the forward selection of feature groups (step B1 of phase 4)."""
from spotforecast.studies.selection import passes, select, spike_flags

QUARTERS = ["MAE 2024Q2", "MAE 2024Q3", "MAE 2024Q4", "MAE 2025Q1"]


def result(mae: float, quarters=None, extreme: float=45.0, alarms: int=0) -> dict:
    values = quarters or [mae] * 4
    return {"MAE": mae, **dict(zip(QUARTERS, values)), "extreme MAE": extreme, "spike false alarms": alarms,
            "negative false alarms": 0}


def test_a_group_has_to_be_better_by_the_gain_and_in_enough_quarters():
    reference = result(14.0)
    assert passes(reference, result(13.8), 0.1, 3)
    assert not passes(reference, result(13.95), 0.1, 3)  # too little
    assert not passes(reference, result(13.8, [13.0, 13.2, 14.1, 14.1]), 0.1, 3)  # better in only 2 quarters


def test_forward_then_backward_removes_what_a_later_group_makes_redundant():
    # x is the base; m carries the information of x and more, b helps too little
    def evaluate(groups):
        mae = 14.0 - 0.3 * ("a" in groups) - 0.05 * ("b" in groups) - 0.4 * ("m" in groups)
        mae -= 0.2 * ("x" in groups and "m" not in groups)
        return result(round(mae, 6))
    chosen, steps = select(evaluate, ["x"], ["a", "b", "m"], 0.1, 3)
    assert chosen == ("a", "m")
    assert [(_s["step"], _s["group"]) for _s in steps] == [("add", "a"), ("add", "m"), ("remove", "x")]


def test_the_second_criterion_is_flagged():
    assert spike_flags(result(14.0, extreme=45.0), result(13.8, extreme=46.5)) == "extreme MAE +1.5"
    assert spike_flags(result(14.0, alarms=1), result(13.8, alarms=3)) == "false alarms +2"
    assert spike_flags(result(14.0), result(13.8, extreme=44.0)) == ""
