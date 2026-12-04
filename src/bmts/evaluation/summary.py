"""Group summaries for the final test (M5-T02): the numbers TEST_PLAN.md section 3 asks for.

Input is one dict per scan: {"id", "patient", "WT_dice", "WT_hd95", "TC_dice", "TC_hd95", "ET_dice", "ET_hd95"},
made from evaluate_case (metrics.py). Nothing is rounded. Each group is summarized on its own; groups are never merged.
HD95 means and standard deviations ignore nan; the nan cases are counted and reported instead of hidden.
"""
from __future__ import annotations

import numpy as np

REGIONS = ("WT", "TC", "ET")
VALIDATION_DICE = {"WT": 0.935, "TC": 0.917, "ET": 0.872}   # TEST_PLAN.md section 5
MARGIN = 0.03                                              # allowed drop below the validation value
BASELINE_MEAN_DICE = 0.765                                 # 3D U-Net baseline
N_WORST = 5


def case_row(case_id: str, results: dict) -> dict:
    """One scan row from evaluate_case output. The patient is the part of the id before '/' (e.g. 'rhuh__RHUH-0002/visit_0')."""
    row = {"id": case_id, "patient": case_id.split("/")[0]}
    for region in REGIONS:
        row[f"{region}_dice"] = float(results[region]["dice"])
        row[f"{region}_hd95"] = float(results[region]["hd95"])
    return row


def _std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def summarize_group(rows: list[dict]) -> dict:
    """Mean and std of Dice and HD95, nan counts, the 5 worst patients and the patient and scan counts."""
    if not rows:
        raise ValueError("no scans to summarize")
    summary = {"n_patients": len({r["patient"] for r in rows}), "n_scans": len(rows), "std": "sample (ddof=1)"}
    for region in REGIONS:
        dice = np.array([r[f"{region}_dice"] for r in rows], dtype=float)
        hd95 = np.array([r[f"{region}_hd95"] for r in rows], dtype=float)
        valid_hd95 = hd95[~np.isnan(hd95)]
        worst = np.argsort(dice, kind="stable")[:N_WORST]        # lowest Dice first
        summary[region] = {
            "dice_mean": float(np.mean(dice)),
            "dice_std": _std(dice),
            "hd95_mean": float(np.mean(valid_hd95)) if len(valid_hd95) else float("nan"),
            "hd95_std": _std(valid_hd95),
            "n_hd95_nan": int(np.isnan(hd95).sum()),
            "worst_5": [{"id": rows[i]["id"], "patient": rows[i]["patient"], "dice": float(dice[i]),
                         "hd95": float(hd95[i])} for i in worst],
        }
    return summary


def group_a_pass_rule(summary: dict) -> dict:
    """Pass rule of group A: each region at most MARGIN below its validation Dice, mean of the three above the baseline."""
    result = {}
    for region in REGIONS:
        mean = summary[region]["dice_mean"]
        result[region] = {"mean": mean, "validation": VALIDATION_DICE[region], "gap": mean - VALIDATION_DICE[region],
                          "ok": mean >= VALIDATION_DICE[region] - MARGIN}
    three = float(np.mean([summary[r]["dice_mean"] for r in REGIONS]))
    result["mean_of_three"] = {"value": three, "baseline": BASELINE_MEAN_DICE, "ok": three > BASELINE_MEAN_DICE}
    result["passed"] = all(result[r]["ok"] for r in REGIONS) and result["mean_of_three"]["ok"]
    return result
