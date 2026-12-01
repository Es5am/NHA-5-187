"""Selection rules of the final test (scripts/final_test.py): which UTSW patients go to which table, chosen from the
manifest only. Synthetic data, no scans and no model."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "final_test.py"
spec = importlib.util.spec_from_file_location("final_test", SCRIPT)
final_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final_test)

RULE = dict(main={"0", "1", "2", "4"}, unscored={"5"})
SEG = "rtumorseg_manual_correction.nii.gz"


def manifest(masks: dict) -> pd.DataFrame:
    """masks: {patient: label_values of the refined mask, or None when there is only the FeTS mask}."""
    rows = []
    for patient, labels in masks.items():
        for scan in ("t1", "t1ce", "t2", "flair"):
            rows.append(dict(subject_id=patient, timepoint_raw="0", scan=scan, file_name=f"brain_{scan}.nii.gz",
                             label_values="", error=""))
        rows.append(dict(subject_id=patient, timepoint_raw="0", scan="seg", file_name="tumorseg_FeTS.nii.gz",
                         label_values="0,1,2,4", error=""))
        if labels:
            rows.append(dict(subject_id=patient, timepoint_raw="0", scan="seg", file_name=SEG, label_values=labels, error=""))
    return pd.DataFrame(rows)


def plan(masks, **kw):
    return final_test.plan_jobs(manifest(masks), set(masks), "utsw", {4: 3}, seg_file=SEG, ambiguous="keep",
                                label_rule=RULE, **kw)


def test_main_wt_only_and_not_scored_patients():
    jobs, excluded, tables = plan({"A": "0,1,2,4", "B": "0,1,2", "C": "0,1,2,3,4", "D": "0,3", "E": "0,1,2,5", "F": None})
    assert tables == {("A", "0"): "main", ("B", "0"): "main", ("C", "0"): "wt_only", ("D", "0"): "wt_only"}
    reasons = {e["patient"]: e["reason"] for e in excluded}
    assert reasons == {"E": "mask has an undocumented label (5)", "F": "no expert mask"}
    assert {j["subject_id"] for j in jobs} == {"A", "B", "C", "D"}          # not-scored patients are never extracted
    assert all(j["file_name"] == SEG for j in jobs if j["scan"] == "seg")    # the FeTS mask is never used


def test_several_mask_files_without_a_choice_stops():
    with pytest.raises(SystemExit):
        final_test.plan_jobs(manifest({"A": "0,1,2,4"}), {"A"}, "utsw", {4: 3}, label_rule=RULE)


def test_wt_counts_every_non_zero_label_after_the_cleaning_map():
    from bmts.evaluation.metrics import evaluate_case
    target = np.zeros((6, 6, 6), np.uint8)
    target[1:4, 1:4, 1:4] = 3                      # label 3 (and the cleaned label 4) only: the meaning is unknown
    pred = np.zeros_like(target)
    pred[1:4, 1:4, 1:4] = 2                        # the model calls it edema: still the same tumor for WT
    assert evaluate_case(pred, target)["WT"]["dice"] == pytest.approx(1.0)


def test_wt_only_rows_do_not_report_tc_and_et(tmp_path):
    # the runner writes nan for TC and ET of the wt_only patients; summarize_group then keeps nan out of the WT numbers
    from bmts.evaluation.summary import summarize_group
    nan = float("nan")
    rows = [dict(id="a/0", patient="a", WT_dice=0.9, WT_hd95=2.0, TC_dice=0.8, TC_hd95=1.0, ET_dice=0.7, ET_hd95=1.0),
            dict(id="b/0", patient="b", WT_dice=0.7, WT_hd95=4.0, TC_dice=nan, TC_hd95=nan, ET_dice=nan, ET_hd95=nan)]
    assert summarize_group(rows[:1])["TC"]["dice_mean"] == pytest.approx(0.8)
    assert summarize_group(rows)["WT"]["dice_mean"] == pytest.approx(0.8)
