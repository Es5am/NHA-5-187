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
    jobs, excluded, tables, _ = plan({"A": "0,1,2,4", "B": "0,1,2", "C": "0,1,2,3,4", "D": "0,3", "E": "0,1,2,5", "F": None})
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


def test_manifest_flag_does_not_exclude_a_scan():
    m = manifest({"A": "0,1,2,4"})
    m.loc[m.scan == "t1", "error"] = "unreadable: HeaderDataError"
    jobs, excluded, _, flagged = final_test.plan_jobs(m, {"A"}, "utsw", {4: 3}, seg_file=SEG, ambiguous="keep",
                                                      label_rule=RULE)
    assert not excluded and {j["subject_id"] for j in jobs} == {"A"}
    assert flagged == {"unreadable: HeaderDataError": 1}


def test_real_utsw_manifest_gives_the_tables_of_the_plan():
    """The repository manifest (CSV only, no scan opened) with the frozen group B rules: TEST_PLAN.md section 2."""
    from bmts.data.cleaning.standardize import LABEL_MAP
    cfg = final_test.GROUPS["B"]
    m = pd.read_csv(SCRIPT.parents[1] / "data" / "manifests" / "utsw_manifest.csv", dtype=str, keep_default_na=False)
    jobs, excluded, tables, _ = final_test.plan_jobs(m, set(m.subject_id) - {""}, "utsw", LABEL_MAP["utsw"], cfg["seg_file"],
                                                     cfg["image_regex"], cfg["ambiguous"], cfg["label_rule"],
                                                     archive="external_utsw_glioma.tar")
    reasons = pd.Series([e["reason"] for e in excluded]).value_counts().to_dict()
    assert reasons == {"no expert mask": 263, "mask has an undocumented label (5)": 5}
    assert pd.Series(list(tables.values())).value_counts().to_dict() == {"main": 241, "wt_only": 116}
    assert {j["file_name"] for j in jobs} == {"brain_t1.nii.gz", "brain_t1ce.nii.gz", "brain_t2.nii.gz",
                                              "brain_flair.nii.gz", "rtumorseg_manual_correction.nii.gz"}


def test_brats_files_listed_twice_are_taken_from_the_main_archive():
    m = pd.read_csv(SCRIPT.parents[1] / "data" / "manifests" / "brats2021_manifest.csv", dtype=str, keep_default_na=False)
    pts = {"BraTS2021_00495", "BraTS2021_00621", "BraTS2021_00000"}
    jobs, excluded, _, _ = final_test.plan_jobs(m, pts, "brats2021", {4: 3}, archive="BraTS2021_Training_Data.tar")
    assert not excluded and len(jobs) == 15
    assert {j["archive"] for j in jobs} == {"BraTS2021_Training_Data.tar"}


@pytest.mark.parametrize("flag", [["--seg-file", "x.nii.gz"], ["--image-regex", "x"], ["--ambiguous-labels", "keep"]])
def test_final_mode_refuses_rule_overrides(flag):
    base = ["--split-csv", "s.csv", "--nnunet-results", "r", "--work-dir", "w", "--out-dir", "o",
            "--final", "--group", "B", "--plan-commit", "abc1234"]
    with pytest.raises(SystemExit):
        final_test.main(base + flag)
