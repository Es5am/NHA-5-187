#!/usr/bin/env python
"""M5-T02 final test (draft, stages 1 and 2): predict with the original nnU-Net checkpoint and score.

Prediction is the same command as M2-T04 and TEST_PLAN.md section 1 (default mirroring on, fold 0, checkpoint_best.pth):
    nnUNetv2_predict -i <in> -o <out> -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer_50epochs -chk checkpoint_best.pth --continue_prediction
Scores come from evaluate_case (metrics.py), with the voxel spacing read from each expert mask header.
Summaries come from bmts.evaluation.summary. Nothing is rounded. Groups are never merged. Run ONE group per Colab session.

1) Dry run on cleaned unlocked data (stage 1, already done on the 188 BraTS validation patients):
    python scripts/final_test.py --split-csv $BASE/qc/split_v1.csv --processed-root /content/processed \
        --nnunet-results $BASE/runs/M2-T04_nnunet/nnUNet_results --work-dir /content/nnunet_work \
        --out-dir $BASE/runs/M5-T02/dryrun --dataset brats2021 --split val

2) Dry run of the extract-and-clean path on unlocked patients (stage 2 code, validation patients only):
    ... --dataset rhuh --split val --from-raw --limit 3        (also mu; for brats2021 the archive is 13.4 GB)

3) Final test of one group, only after TEST_PLAN.md is locked:
    python scripts/final_test.py --final --group A --plan-commit <hash> --split-csv ... --nnunet-results ... \
        --work-dir /content/nnunet_work --out-dir $BASE/runs/M5-T02
    The file and label rules of each group are fixed in GROUPS (part of the locked code version). In final mode
    --seg-file, --image-regex and --ambiguous-labels are refused. Group B (UTSW) uses rtumorseg_manual_correction as the
    reference mask, the FeTS images (brain_<scan>.nii.gz) and the label rules of TEST_PLAN.md section 2.

Final mode refuses to start when: the plan still has [FILL IN]; scripts or src differ from the plan's "Code version"; the git tree
has uncommitted changes; the split file or the checkpoint SHA-256 differs from the plan; or the group's results folder
already exists (the test runs once; use --resume only to continue the same interrupted run, same commit and plan).
Scans are left out only when they have no expert mask, have an undocumented label (UTSW label 5) or cannot be read
(checksum or cleaning fails); they are listed in excluded.csv, never dropped silently. A flag in the manifest error
column (e.g. "unreadable: HeaderDataError" for BraTS 2021) does not exclude a scan: the number of flagged files is saved
in run_meta.json, and the checksum check and the cleaning decide.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CHECKPOINT_SHA256 = "7dcb450bf5455a0c62c9e1b368ee6341c687f555528d5ed3cd3399d88ea0f5e0"   # TEST_PLAN.md section 1
PLAN_SPLIT_SHA256 = "a11d0ab1b19ebfa9845970b2532f50a184da43ec91fbda2c4a640c1cee5acedc"   # TEST_PLAN.md section 7
MODEL_SUBDIR = "Dataset501_BraTS2021/nnUNetTrainer_50epochs__nnUNetPlans__3d_fullres"
DATASET_ID, CONFIG, FOLD, TRAINER, CHECKPOINT = "501", "3d_fullres", "0", "nnUNetTrainer_50epochs", "checkpoint_best.pth"
MODALITIES = ("t1", "t1ce", "t2", "flair")            # nnU-Net channels _0000 to _0003
UNLOCKED_SPLITS = ("train", "val")
ALLOWED_LABELS = {"mu": {0, 1, 2, 3, 4}}                # MU label 4 = resection cavity: kept, and outside WT, TC and ET
DEFAULT_LABELS = {0, 1, 2, 3}
GROUPS = {                                               # TEST_PLAN.md section 2
    "A": dict(name="Locked BraTS 2021 test", dataset="brats2021", split="test", expected=188),
    # B: reference = refined mask; labels chosen from the manifest (never by opening a mask). See UTSW_NOTES.
    # Images: the FeTS-processed files (brain_t1/t1ce/t2/flair.nii.gz), the ones the masks were drawn on; not the *_ants files.
    "B": dict(name="External A: UTSW-Glioma", dataset="utsw", split="external", expected=625,
              seg_file="rtumorseg_manual_correction.nii.gz", image_regex=r"^brain_(?:t1|t1ce|t2|flair)\.nii\.gz$",
              ambiguous="keep", label_rule=dict(main={"0", "1", "2", "4"}, unscored={"5"})),
    "C": dict(name="External B: BraTS-Africa", dataset="africa", split="external", expected=146),
    "D1": dict(name="Post-treatment: MU-Glioma-Post", dataset="mu", split="test", expected=30),
    "D2": dict(name="Longitudinal: RHUH-GBM", dataset="rhuh", split="test", expected=6),
}


UTSW_NOTES = ("UTSW-Glioma: the reference mask is rtumorseg_manual_correction (362 refined patients). Patients without a refined "
              "mask are not scored. The published description (TCIA collection page, Reddy et al. 2026) does not document the "
              "meaning of labels 3 and 5 in the refined masks: patients with label 5 are not scored, and patients with label 3 "
              "are only in the WT-only table (WT = every non-zero label); the main table uses the patients whose mask has only "
              "labels 0, 1, 2 and 4.")


# ---------- small helpers ----------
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


# ---------- guards ----------
def check_checkpoint(results_dir: Path) -> Path:
    path = results_dir / MODEL_SUBDIR / f"fold_{FOLD}" / CHECKPOINT
    if not path.is_file():
        sys.exit(f"REFUSED: checkpoint not found: {path}")
    digest = sha256(path)
    if digest != CHECKPOINT_SHA256:
        sys.exit(f"REFUSED: checkpoint SHA-256 {digest} differs from the plan ({CHECKPOINT_SHA256}).")
    return path


def plan_code_version(plan_path: Path) -> str:
    """Code version written in the locked plan. Works for the plain-text table and for a Markdown table row."""
    text = plan_path.read_text(encoding="utf-8")
    if re.search(r"fill\s*in", text, re.IGNORECASE):
        sys.exit("REFUSED: TEST_PLAN.md still has a FILL IN placeholder (the plan is not locked).")
    m = re.search(r"Code version.*?commit hash\W*([0-9a-fA-F]{7,40})\b", text)
    if not m:
        sys.exit("REFUSED: could not read the 'Code version' commit hash from TEST_PLAN.md.")
    return m.group(1).lower()


def final_guards(args, out: Path, checkpoint_sha: str) -> dict:
    plan_code = plan_code_version(Path(args.plan))
    head = git("rev-parse", "HEAD").lower()
    if subprocess.run(["git", "cat-file", "-e", f"{plan_code}^{{commit}}"], capture_output=True).returncode != 0:
        sys.exit(f"REFUSED: the plan's code version {plan_code} is not a commit of this repository.")
    # the plan itself is committed after the code, so HEAD may be newer: the code (scripts, src) must be the same
    if subprocess.run(["git", "diff", "--quiet", plan_code, "HEAD", "--", "scripts", "src"]).returncode != 0:
        sys.exit(f"REFUSED: scripts or src differ from the code version {plan_code} written in the plan.")
    if git("status", "--porcelain", "--untracked-files=no"):          # e.g. __pycache__ folders do not count
        sys.exit("REFUSED: the git tree has uncommitted changes.")
    if sha256(args.split_csv) != PLAN_SPLIT_SHA256:
        sys.exit("REFUSED: split file SHA-256 differs from the one in the plan.")
    identity = {"git_head": head, "plan_commit": args.plan_commit, "checkpoint_sha256": checkpoint_sha}
    meta_path = out / "run_meta.json"
    if out.exists():
        if not args.resume:
            sys.exit(f"REFUSED: {out} already exists. The final test runs once; write any re-run in the Amendments table "
                     "first. Use --resume only to continue the same interrupted run.")
        old = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        if any(old.get(k) != v for k, v in identity.items()):
            sys.exit("REFUSED: --resume needs the same commit, plan commit and checkpoint as the first run.")
    return identity


# ---------- stage 2: from the raw archive to cleaned scans ----------
def patients_of(split_csv, dataset: str, split: str) -> dict:
    """{subject: canonical_subject_id} of the patients of one split of one dataset (the split file decides)."""
    import pandas as pd
    t = pd.read_csv(split_csv, dtype=str, keep_default_na=False)
    rows = t[(t.dataset_source == dataset) & (t.split == split)]
    return {c.split("__", 1)[-1]: c for c in sorted(set(rows.canonical_subject_id))}


def plan_jobs(manifest, patients, dataset, label_map, seg_file=None, image_regex=None, ambiguous="stop", label_rule=None,
              archive=None):
    """Choose the files to clean from the manifest. Returns (jobs, excluded). Stops (instead of guessing) when a scan has
    several candidate files, or when a mask has both a label and the label it is mapped to. With label_rule (UTSW) the
    table of each scan is decided from the label_values column of the manifest: "main", "wt_only", or not scored.
    A flag in the manifest error column does not exclude a scan (the checksum and the cleaning decide); the flagged files
    are counted in the fourth return value. With archive (the file name of the tar that is read), only files listed in
    that archive are used: BraTS2021_00495 and _00621 are listed twice, once more in their own small tar, with the same
    SHA-256."""
    needed = (*MODALITIES, "seg")
    df = manifest[manifest.subject_id.isin(patients) & manifest.scan.isin(needed)]
    if archive and (df.archive == archive).any():
        df = df[df.archive == archive]
    if seg_file:
        df = df[(df.scan != "seg") | (df.file_name == seg_file)]
    if image_regex:
        df = df[(df.scan == "seg") | df.file_name.str.contains(image_regex, regex=True)]
    jobs, excluded, dup_msgs, amb_msgs, tables, flagged = [], [], [], [], {}, Counter()
    for p in sorted(set(patients) - set(df.subject_id)):
        excluded.append(dict(patient=p, timepoint="", reason="no matching file in the manifest"))
    for (subject, tp), g in df.groupby(["subject_id", "timepoint_raw"], sort=True):
        counts = g.scan.value_counts()
        dups = counts[counts > 1]
        if len(dups):
            dup_msgs.append(f"{subject}/{tp}: " + "; ".join(f"{s} has {n} files ({', '.join(g[g.scan == s].file_name)})"
                                                            for s, n in dups.items()))
            continue
        missing = [s for s in needed if s not in set(g.scan)]
        if missing:
            excluded.append(dict(patient=subject, timepoint=tp,
                                 reason="no expert mask" if missing == ["seg"] else f"no {', '.join(missing)}"))
            continue
        flagged.update(e for e in g.error if e)               # counted, not excluded
        labels = {x.strip() for x in g[g.scan == "seg"].label_values.iloc[0].split(",") if x.strip()}
        if label_rule:
            bad = labels & label_rule["unscored"]
            if bad:
                excluded.append(dict(patient=subject, timepoint=tp, reason=f"mask has an undocumented label ({','.join(sorted(bad))})"))
                continue
            tables[(subject, tp)] = "main" if labels <= label_rule["main"] else "wt_only"
        clash = [f"{old}->{new}" for old, new in label_map.items() if str(old) in labels and str(new) in labels]
        if clash and not label_rule:
            if ambiguous == "exclude":
                excluded.append(dict(patient=subject, timepoint=tp, reason=f"mask has both labels of {clash[0]}"))
                continue
            if ambiguous == "stop":
                amb_msgs.append(f"{subject}/{tp}: labels {sorted(labels)}")
                continue
        jobs.extend(g.to_dict("records"))
    if dup_msgs:
        sys.exit(f"STOP: {len(dup_msgs)} scans have several candidate files, e.g.\n  " + "\n  ".join(dup_msgs[:8]) +
                 "\nDecide which file to use (--seg-file for the mask, --image-regex for the images) and run again.")
    if amb_msgs:
        sys.exit(f"STOP: {len(amb_msgs)} masks contain both labels of a label map {label_map}, e.g.\n  " +
                 "\n  ".join(amb_msgs[:8]) + "\nDecide with --ambiguous-labels exclude|keep.")
    return jobs, excluded, tables, dict(flagged)


def _norm(name: str) -> str:
    """Archive member names may or may not start with './' (BraTS 2021 does); compare without it."""
    return name[2:] if name.startswith("./") else name


def extract_and_clean(S, tar_path, jobs, raw_dir, processed_root, dataset):
    """Read the archive once; for each wanted file: extract, check its SHA-256 from the manifest, clean it, delete the raw file."""
    def out_path(j):
        return Path(processed_root) / dataset / j["subject_id"] / str(j["timepoint_raw"]) / f"{j['scan']}.nii.gz"

    todo = {_norm(j["path_in_archive"]): j for j in jobs if not out_path(j).exists()}      # a re-run skips finished files
    failures, wanted = [], set(todo)
    print(f"cleaning: {len(jobs)} files planned, {len(todo)} still to do")
    if wanted:
        with tarfile.open(tar_path, "r|", bufsize=16 * 1024 * 1024) as tar:
            for member in tar:
                key = _norm(member.name)
                if key not in wanted:
                    continue
                tar.extract(member, raw_dir, filter="data")
                j, raw_file = todo[key], Path(raw_dir) / member.name
                if sha256(raw_file) != j["sha256"]:
                    raise RuntimeError(f"checksum mismatch: {key}")
                status, error = S.standardize_file(SimpleNamespace(dataset=dataset, scan=j["scan"], path=str(raw_file),
                                                                   out_path=str(out_path(j))))
                if status not in ("done", "skipped"):
                    failures.append(dict(patient=j["subject_id"], timepoint=j["timepoint_raw"], reason=f"cleaning failed: {j['scan']}: {error}"))
                raw_file.unlink()
                wanted.discard(key)
                if not wanted:
                    break
        if wanted:
            raise RuntimeError(f"{len(wanted)} planned files were not found in {tar_path}, e.g. {sorted(wanted)[:3]}")
    return failures


# ---------- prediction and scoring ----------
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


def write_excluded(path: Path, excluded: list):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["patient", "timepoint", "reason"])
        w.writeheader()
        w.writerows(excluded)


def predict_and_score(cases, args, work, pred_dir, allowed, per_case, tables=None):
    names = prepare_inputs(cases, work / "images")
    command = run_predict(work / "images", pred_dir, Path(args.nnunet_results), work)
    done = load_done(per_case)                                 # a re-run continues where it stopped
    tables = tables or {}
    text_cols = ("id", "patient", "spacing_zyx", "table")
    fields = ["id", "patient", "table", "spacing_zyx"] + [f"{r}_{m}" for r in ("WT", "TC", "ET") for m in ("dice", "hd95")]
    rows = [{k: (v if k in text_cols else float(v)) for k, v in r.items()} for r in done.values()]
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
            row["table"] = tables.get(case["id"], "main")
            if row["table"] == "wt_only":                      # only WT is reported when label 3 is present
                for region in ("TC", "ET"):
                    row[f"{region}_dice"] = row[f"{region}_hd95"] = float("nan")
            writer.writerow(row)
            f.flush()
            rows.append(row)
            print(f"  {i}/{len(names)} {case['id']}  WT/TC/ET Dice {row['WT_dice']:.3f}/{row['TC_dice']:.3f}/{row['ET_dice']:.3f}")
    return rows, command


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--processed-root", default="/content/processed")
    ap.add_argument("--nnunet-results", required=True, help="the nnUNet_results folder (contains Dataset501_BraTS2021)")
    ap.add_argument("--work-dir", required=True, help="local scratch folder for the nnU-Net inputs")
    ap.add_argument("--out-dir", required=True, help="results folder (use a Drive folder); final mode adds /<group>")
    ap.add_argument("--dataset", default="brats2021", help="dry run only")
    ap.add_argument("--split", default="val", help="dry run only (train or val)")
    ap.add_argument("--limit", type=int, default=None, help="dry run only: first N patients")
    ap.add_argument("--from-raw", action="store_true", help="dry run: extract and clean from the raw archive (stage 2 code path)")
    ap.add_argument("--final", action="store_true", help="final test of one group on locked data")
    ap.add_argument("--group", choices=list(GROUPS))
    ap.add_argument("--plan-commit", help="commit hash of the locked plan on main (recorded in the results)")
    ap.add_argument("--plan", default="docs/TEST_PLAN.md")
    ap.add_argument("--resume", action="store_true", help="continue the same interrupted final run")
    ap.add_argument("--manifest-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "manifests"))
    ap.add_argument("--raw-dir", default="/content/raw_tmp")
    ap.add_argument("--tar", help="raw archive; default: the path in bmts.data.cleaning.standardize.TARS")
    ap.add_argument("--seg-file", help="file name of the expert mask when a patient has several (UTSW)")
    ap.add_argument("--image-regex", help="keep only image files whose name matches (when there are several variants)")
    ap.add_argument("--ambiguous-labels", choices=["stop", "exclude", "keep"], default=None,
                    help="masks that have both label 3 and label 4 while 4 is mapped to 3 (UTSW)")
    args = ap.parse_args(argv)

    if args.final:
        if not (args.group and args.plan_commit):
            ap.error("--final needs --group and --plan-commit")
        if args.limit or args.from_raw:
            ap.error("--limit and --from-raw are for the dry run only")
        if args.seg_file or args.image_regex or args.ambiguous_labels:
            ap.error("in final mode the file and label rules come from GROUPS (the locked code); "
                     "--seg-file, --image-regex and --ambiguous-labels are refused")
        cfg = GROUPS[args.group]
        dataset, split, allow_lockbox = cfg["dataset"], cfg["split"], True
        out, from_raw = Path(args.out_dir) / args.group, True
    else:
        dataset, split, allow_lockbox = args.dataset, args.split, False
        if split not in UNLOCKED_SPLITS:
            sys.exit(f"REFUSED: without --final only {UNLOCKED_SPLITS} are accepted, not '{split}'.")
        cfg, out, from_raw = None, Path(args.out_dir), args.from_raw

    from bmts.data.datasets.brats import list_cases
    from bmts.data.splits import check_subject
    from bmts.evaluation.summary import VALIDATION_DICE, group_a_pass_rule, summarize_group

    checkpoint = check_checkpoint(Path(args.nnunet_results))
    identity = final_guards(args, out, CHECKPOINT_SHA256) if args.final else {}
    out.mkdir(parents=True, exist_ok=True)

    patients = patients_of(args.split_csv, dataset, split)
    if args.limit:
        patients = dict(list(patients.items())[:args.limit])
    for subject in patients:                                   # refuses locked patients unless allow_lockbox=True
        check_subject(args.split_csv, dataset, subject, allow_lockbox=allow_lockbox)
    if cfg and len(patients) != cfg["expected"]:
        print(f"WARNING: the split file has {len(patients)} patients for group {args.group}, the plan says {cfg['expected']}")
    print(f"{len(patients)} patients ({dataset}, {split})" + (f", group {args.group}: {cfg['name']}" if cfg else ""))

    excluded, tables, flagged = [], {}, {}
    seg_file = args.seg_file or (cfg or {}).get("seg_file")
    image_regex = args.image_regex or (cfg or {}).get("image_regex")
    ambiguous = args.ambiguous_labels or (cfg or {}).get("ambiguous", "stop")
    if from_raw:
        import pandas as pd
        from bmts.data.cleaning import standardize as S
        manifest = pd.read_csv(Path(args.manifest_dir) / f"{dataset}_manifest.csv", dtype=str, keep_default_na=False)
        tar_path = Path(args.tar or S.TARS[dataset])
        jobs, excluded, table_of, flagged = plan_jobs(manifest, set(patients), dataset, S.LABEL_MAP.get(dataset, {}),
                                                      seg_file, image_regex, ambiguous, (cfg or {}).get("label_rule"),
                                                      archive=tar_path.name)
        if flagged:
            print(f"manifest flags (not a reason to exclude; checksum and cleaning decide): {flagged}")
        tables = {f"{patients[s]}/{tp}": t for (s, tp), t in table_of.items()}
        failures = extract_and_clean(S, tar_path, jobs, args.raw_dir, args.processed_root, dataset)
        excluded += failures
        cases = list_cases(args.split_csv, args.processed_root, splits=(split,), datasets=(dataset,),
                           allow_lockbox=allow_lockbox, on_missing="skip")
        cases = [c for c in cases if c["id"].split("/")[0].split("__", 1)[-1] in patients]
        failed = {(f["patient"], str(f["timepoint"])) for f in failures}
        cases = [c for c in cases if (c["id"].split("/")[0].split("__", 1)[-1], c["id"].split("/")[1]) not in failed]
    else:
        cases = list_cases(args.split_csv, args.processed_root, splits=(split,), datasets=(dataset,), limit=args.limit,
                           allow_lockbox=allow_lockbox, on_missing="error")
    if not cases:
        sys.exit("no scans to score")
    write_excluded(out / "excluded.csv", excluded)
    print(f"{len(cases)} scans of {len({c['id'].split('/')[0] for c in cases})} patients to score; {len(excluded)} excluded (excluded.csv)")

    meta = {"mode": "FINAL" if args.final else "DRY RUN (unlocked splits only)", "group": args.group,
            "date": dt.datetime.now().isoformat(timespec="seconds"), "dataset": dataset, "split": split,
            "limit": args.limit, "from_raw": from_raw, "seg_file": seg_file, "image_regex": image_regex,
            "ambiguous_labels": ambiguous, "manifest_flagged_files": flagged, "git_head": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "plan_commit": args.plan_commit, "checkpoint": str(checkpoint),
            "checkpoint_sha256": CHECKPOINT_SHA256, "split_csv_sha256": sha256(args.split_csv)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    pred_dir = out / "predictions" if args.final else Path(args.work_dir) / "predictions"      # on Drive in final mode: resumable
    rows, command = predict_and_score(cases, args, Path(args.work_dir), pred_dir, ALLOWED_LABELS.get(dataset, DEFAULT_LABELS),
                                      out / "per_case.csv", tables)

    main_rows = [r for r in rows if r.get("table", "main") == "main"]
    summary = summarize_group(main_rows)
    summary.update(expected_patients=len(patients), n_excluded=len(excluded),
                   excluded_reasons=dict(Counter(e["reason"].split(":")[0] for e in excluded)))
    wt_rows = [r for r in rows if r.get("table", "main") in ("main", "wt_only")]
    if len(wt_rows) != len(main_rows):                         # UTSW: extra table with WT only (main + label-3 patients)
        wt = summarize_group(wt_rows)
        summary["wt_only_table"] = {k: wt[k] for k in ("n_patients", "n_scans", "std", "WT")}
        summary["notes"] = [UTSW_NOTES]
    if args.final and args.group == "A":
        summary["pass_rule"] = group_a_pass_rule(summary)
    if dataset == "brats2021" and split == "val":              # for the dry run: compare with the M2-T04 values
        summary["reference_validation_dice"] = {r: {"expected": VALIDATION_DICE[r], "got": summary[r]["dice_mean"],
                                                    "gap": summary[r]["dice_mean"] - VALIDATION_DICE[r]} for r in VALIDATION_DICE}
    (out / "summary.json").write_text(json.dumps(clean({"meta": {**meta, "command": command}, "summary": summary}), indent=2))
    print(f"\nWritten to {out}/ (per_case.csv, excluded.csv, summary.json, run_meta.json)")
    print(f"patients scored={summary['n_patients']} of {len(patients)}, scans={summary['n_scans']}, excluded={len(excluded)}")
    for region in ("WT", "TC", "ET"):
        s = summary[region]
        print(f"  {region}: Dice {s['dice_mean']:.4f} (sd {s['dice_std']:.4f}), HD95 {s['hd95_mean']:.2f} mm, nan {s['n_hd95_nan']}")
    if "wt_only_table" in summary:
        w = summary["wt_only_table"]
        print(f"  WT-only table: patients={w['n_patients']}, Dice {w['WT']['dice_mean']:.4f} (sd {w['WT']['dice_std']:.4f}), "
              f"HD95 {w['WT']['hd95_mean']:.2f} mm\n  {UTSW_NOTES}")


if __name__ == "__main__":
    main()
