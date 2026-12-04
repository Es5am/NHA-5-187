import math

import pytest

from bmts.evaluation.summary import case_row, group_a_pass_rule, summarize_group


def _row(case_id, wt=0.9, tc=0.9, et=0.9, hd=2.0):
    results = {r: {"dice": d, "hd95": hd} for r, d in (("WT", wt), ("TC", tc), ("ET", et))}
    return case_row(case_id, results)


def test_patient_and_scan_counts():
    rows = [_row("rhuh__RHUH-0002/visit_0"), _row("rhuh__RHUH-0002/visit_1"), _row("rhuh__RHUH-0003/visit_0")]
    summary = summarize_group(rows)
    assert (summary["n_patients"], summary["n_scans"]) == (2, 3)


def test_mean_std_and_nan_are_counted_not_hidden():
    rows = [_row("a/t0", et=1.0, hd=2.0), _row("b/t0", et=0.0, hd=float("nan")), _row("c/t0", et=0.5, hd=4.0)]
    et = summarize_group(rows)["ET"]
    assert et["dice_mean"] == pytest.approx(0.5)
    assert et["dice_std"] == pytest.approx(0.5)               # sample std of 1.0, 0.0, 0.5
    assert et["hd95_mean"] == pytest.approx(3.0)              # nan ignored
    assert et["n_hd95_nan"] == 1


def test_five_worst_by_dice_lowest_first():
    rows = [_row(f"p{i}/t0", wt=i / 10) for i in range(8)]
    worst = summarize_group(rows)["WT"]["worst_5"]
    assert [w["patient"] for w in worst] == ["p0", "p1", "p2", "p3", "p4"]
    assert worst[0]["dice"] == 0.0


def test_single_scan_has_nan_std_and_all_nan_hd95_mean():
    summary = summarize_group([_row("a/t0", hd=float("nan"))])
    assert math.isnan(summary["WT"]["dice_std"]) and math.isnan(summary["WT"]["hd95_mean"])


def test_empty_group_is_an_error():
    with pytest.raises(ValueError):
        summarize_group([])


def test_group_a_pass_rule():
    good = summarize_group([_row("a/t0", wt=0.93, tc=0.90, et=0.85)])
    assert group_a_pass_rule(good)["passed"]
    bad = summarize_group([_row("a/t0", wt=0.93, tc=0.90, et=0.80)])      # ET more than 0.03 below 0.872
    assert not group_a_pass_rule(bad)["ET"]["ok"] and not group_a_pass_rule(bad)["passed"]
    low = summarize_group([_row("a/t0", wt=0.9, tc=0.9, et=0.0)])
    assert not group_a_pass_rule(low)["mean_of_three"]["ok"]
