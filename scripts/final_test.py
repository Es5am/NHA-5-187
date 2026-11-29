#!/usr/bin/env python
"""M5-T02 final test, STAGE 1 (draft): predict with the original nnU-Net checkpoint and score, on cleaned data.

Stage 1 is the DRY RUN. It only accepts the train and val splits; locked splits (test, external) are refused.
Stage 2 (extract from the raw tar files, check checksums, clean, locked groups) is added after the plan is locked.

Prediction is the same command as M2-T04 and M5 plan section 1 (default mirroring on, fold 0, checkpoint_best.pth):
    nnUNetv2_predict -i <in> -o <out> -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer_50epochs -chk checkpoint_best.pth --continue_prediction
Scores come from evaluate_case (metrics.py); the voxel spacing is read from the header of each expert mask.
Summaries come from bmts.evaluation.summary. Nothing is rounded. Groups are never merged.

Colab example (cleaned validation data already in /content/processed, see standardize.regenerate):
    python scripts/final_test.py --split-csv $BASE/qc/split_v1.csv --processed-root /content/processed \\
        --nnunet-results $BASE/runs/M2-T04_nnunet/nnUNet_results --work-dir /content/nnunet_work \\
        --out-dir $BASE/runs/M5-T02/dryrun_brats2021_val --dataset brats2021 --split val
Add --limit 5 for a quick check (the numbers of a small subset are not comparable with the 188 patients).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CHECKPOINT_SHA256 = "7dcb450bf5455a0c62c9e1b368ee6341c687f555528d5ed3cd3399d88ea0f5e0"   # TEST_PLAN.md section 1
MODEL_SUBDIR = "Dataset501_BraTS2021/nnUNetTrainer_50epochs__nnUNetPlans__3d_fullres"
DATASET_ID, CONFIG, FOLD, TRAINER, CHECKPOINT = "501", "3d_fullres", "0", "nnUNetTrainer_50epochs", "checkpoint_best.pth"
MODALITIES = ("t1", "t1ce", "t2", "flair")            # nnU-Net channels _0000 to _0003
UNLOCKED_SPLITS = ("train", "val")
ALLOWED_LABELS = {"mu": {0, 1, 2, 3, 4}}                # MU label 4 = resection cavity: kept, and outside WT, TC and ET
DEFAULT_LABELS = {0, 1, 2, 3}
EXPECTED_VAL_BRATS = 188


def sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def clean(x):
    """nan -> None so the JSON file is valid."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.floating):
        return clean(float(x))
    return x


def nnunet_name(case_id: str) -> str:
    """File stem for nnU-Net: 'brats2021__BraTS2021_00000/0' -> 'brats2021__BraTS2021_00000_t0'."""
    return case_id.replace("/", "_t")


def check_checkpoint(results_dir: Path) -> Path:
    path = results_dir / MODEL_SUBDIR / f"fold_{FOLD}" / CHECKPOINT
    if not path.is_file():
        sys.exit(f"REFUSED: checkpoint not found: {path}")
    digest = sha256(path)
    if digest != CHECKPOINT_SHA256:
        sys.exit(f"REFUSED: checkpoint SHA-256 {digest} differs from the plan ({CHECKPOINT_SHA256}).")
    return path


def prepare_inputs(cases: list, img_dir: Path) -> dict:
    """Link (or copy) the four cleaned scans of each case as <name>_0000 to _0003. Returns {name: case}."""
    img_dir.mkdir(parents=True, exist_ok=True)
    names = {}
    for case in cases:
        name = nnunet_name(case["id"])
        names[name] = case
        for channel, modality in enumerate(MODALITIES):
            target = img_dir / f"{name}_{channel:04d}.nii.gz"
            if target.exists() or target.is_symlink():
                continue
            try:
                os.symlink(os.path.abspath(case[modality]), target)
            except OSError:                                   # e.g. Windows without symlink rights
                shutil.copy(case[modality], target)
    return names


def run_predict(img_dir: Path, pred_dir: Path, results_dir: Path, work_dir: Path) -> list:
    env = dict(os.environ, nnUNet_results=str(results_dir), nnUNet_raw=str(work_dir / "nnUNet_raw"),
               nnUNet_preprocessed=str(work_dir / "nnUNet_preprocessed"))
    for key in ("nnUNet_raw", "nnUNet_preprocessed"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["nnUNetv2_predict", "-i", str(img_dir), "-o", str(pred_dir), "-d", DATASET_ID, "-c", CONFIG, "-f", FOLD,
           "-tr", TRAINER, "-chk", CHECKPOINT, "--continue_prediction"]       # default mirroring stays on
    print("running:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)
    return cmd


def read_mask(path):
    """(array in z,y,x order, spacing in z,y,x order, origin) of a NIfTI mask."""
    import SimpleITK as sitk
    img = sitk.ReadImage(str(path))
    return (sitk.GetArrayFromImage(img), tuple(float(s) for s in img.GetSpacing()[::-1]),
            tuple(float(o) for o in img.GetOrigin()))


def score_case(case: dict, pred_path: Path, allowed_labels: set) -> dict:
    from bmts.evaluation.metrics import evaluate_case
    from bmts.evaluation.summary import case_row

    target, spacing, origin = read_mask(case["seg"])
    pred, pred_spacing, pred_origin = read_mask(pred_path)
    if pred.shape != target.shape:
        raise RuntimeError(f"{case['id']}: prediction {pred.shape} and expert mask {target.shape} differ")
    if not (np.allclose(spacing, pred_spacing, atol=1e-3) and np.allclose(origin, pred_origin, atol=1e-2)):
        raise RuntimeError(f"{case['id']}: prediction and expert mask are not on the same grid")
    labels = set(np.unique(target).tolist())
    if not labels <= allowed_labels:
        raise RuntimeError(f"{case['id']}: unexpected labels {sorted(labels - allowed_labels)} in the expert mask")
    row = case_row(case["id"], evaluate_case(pred, target, spacing=spacing))   # spacing from the mask header
    row["spacing_zyx"] = "x".join(f"{s:g}" for s in spacing)
    return row


def load_done(csv_path: Path) -> dict:
    if not csv_path.is_file():
        return {}
    with open(csv_path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--processed-root", required=True)
    ap.add_argument("--nnunet-results", required=True, help="the nnUNet_results folder (contains Dataset501_BraTS2021)")
    ap.add_argument("--work-dir", required=True, help="local scratch folder for the nnU-Net inputs and predictions")
    ap.add_argument("--out-dir", required=True, help="where per_case.csv and summary.json go (use a Drive folder)")
    ap.add_argument("--dataset", default="brats2021")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    if args.split not in UNLOCKED_SPLITS:
        sys.exit(f"REFUSED: stage 1 is the dry run and only accepts {UNLOCKED_SPLITS}, not '{args.split}'.")
    from bmts.data.datasets.brats import list_cases
    from bmts.data.splits import check_subject
    from bmts.evaluation.summary import VALIDATION_DICE, summarize_group

    checkpoint = check_checkpoint(Path(args.nnunet_results))
    cases = list_cases(args.split_csv, args.processed_root, splits=(args.split,), datasets=(args.dataset,),
                       limit=args.limit, allow_lockbox=False, on_missing="error")
    for case in cases:                                         # refuses locked patients (allow_lockbox stays False)
        subject = case["id"].split("/")[0].split("__", 1)[-1]
        check_subject(args.split_csv, args.dataset, subject, allow_lockbox=False)
    if args.dataset == "brats2021" and args.split == "val" and args.limit is None and \
            len({c["id"].split("/")[0] for c in cases}) != EXPECTED_VAL_BRATS:
        print(f"WARNING: expected {EXPECTED_VAL_BRATS} validation patients, found {len(cases)} scans")
    print(f"{len(cases)} scans of {len({c['id'].split('/')[0] for c in cases})} patients ({args.dataset}, {args.split})")

    work, out = Path(args.work_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = prepare_inputs(cases, work / "images")
    pred_dir = work / "predictions"
    command = run_predict(work / "images", pred_dir, Path(args.nnunet_results), work)

    allowed = ALLOWED_LABELS.get(args.dataset, DEFAULT_LABELS)
    per_case = out / "per_case.csv"
    done = load_done(per_case)                                 # a re-run continues where it stopped
    fields = ["id", "patient", "spacing_zyx"] + [f"{r}_{m}" for r in ("WT", "TC", "ET") for m in ("dice", "hd95")]
    rows = [{k: (float(v) if k not in ("id", "patient", "spacing_zyx") else v) for k, v in r.items()}
            for r in done.values()]
    with open(per_case, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not done:
            writer.writeheader()
        for i, (name, case) in enumerate(names.items(), 1):
            if case["id"] in done:
                continue
            pred_path = pred_dir / f"{name}.nii.gz"
            if not pred_path.is_file():
                raise FileNotFoundError(f"no prediction for {case['id']}: {pred_path}")
            row = score_case(case, pred_path, allowed)
            writer.writerow(row)
            f.flush()
            rows.append(row)
            print(f"  {i}/{len(names)} {case['id']}  WT/TC/ET Dice {row['WT_dice']:.3f}/{row['TC_dice']:.3f}/{row['ET_dice']:.3f}")

    summary = summarize_group(rows)
    if args.dataset == "brats2021" and args.split == "val":     # for the dry run: compare with the M2-T04 values
        summary["reference_validation_dice"] = {r: {"expected": VALIDATION_DICE[r], "got": summary[r]["dice_mean"],
                                                    "gap": summary[r]["dice_mean"] - VALIDATION_DICE[r]} for r in VALIDATION_DICE}
    meta = {"stage": "1 (dry run, cleaned data, unlocked splits only)", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "dataset": args.dataset, "split": args.split, "limit": args.limit, "git_head": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "checkpoint": str(checkpoint), "checkpoint_sha256": CHECKPOINT_SHA256,
            "split_csv_sha256": sha256(args.split_csv), "command": command}
    (out / "summary.json").write_text(json.dumps(clean({"meta": meta, "summary": summary}), indent=2))
    print(f"\nWritten: {per_case} and {out / 'summary.json'}")
    print(f"patients={summary['n_patients']} scans={summary['n_scans']}")
    for region in ("WT", "TC", "ET"):
        s = summary[region]
        print(f"  {region}: Dice {s['dice_mean']:.4f} (sd {s['dice_std']:.4f}), HD95 {s['hd95_mean']:.2f} mm, nan {s['n_hd95_nan']}")


if __name__ == "__main__":
    main()
