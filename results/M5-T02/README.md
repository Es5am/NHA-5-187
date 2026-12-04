# M5-T02 results: the final test

Run with `scripts/final_test.py --final` (Colab notebook `notebooks/11_m5_t02_final_test.ipynb`), following the locked
plan in [`docs/TEST_PLAN.md`](../../docs/TEST_PLAN.md) (plan commit `e698951`, locked on 1 Dec 2026). Every group ran
with the same code (`c6db7a8`, no local changes) and the registered seg-model v1 checkpoint (SHA-256 `7dcb450b…f5e0`).
Nothing was retrained or tuned, and each group ran once.

> Research prototype for decision support. These are test results on public datasets, not clinical performance.

## Results

Mean ± standard deviation (sample, ddof = 1) over the scans of each group. Groups are scored separately and never
merged into one number.

| Group | Patients / scans | WT Dice | TC Dice | ET Dice | HD95 WT / TC / ET (mm) | HD95 nan WT / TC / ET |
| --- | --- | --- | --- | --- | --- | --- |
| A. BraTS 2021 locked test | 188 / 188 | 0.930 ± 0.074 | 0.907 ± 0.151 | 0.867 ± 0.183 | 4.87 / 4.34 / 2.62 | 0 / 0 / 4 |
| B. UTSW-Glioma (other hospital) | 241 / 241 | 0.918 ± 0.114 | 0.633 ± 0.427 | 0.681 ± 0.394 | 5.68 / 7.82 / 3.94 | 0 / 29 / 52 |
| C. BraTS-Africa (other population) | 146 / 146 | 0.891 ± 0.120 | 0.787 ± 0.245 | 0.772 ± 0.203 | 7.52 / 9.29 / 5.49 | 1 / 2 / 2 |
| D1. MU-Glioma-Post (after treatment) | 30 / 110 | 0.770 ± 0.226 | 0.506 ± 0.372 | 0.640 ± 0.336 | 11.55 / 10.16 / 6.88 | 2 / 11 / 14 |
| D2. RHUH-GBM (before and after surgery) | 6 / 18 | 0.794 ± 0.219 | 0.562 ± 0.465 | 0.555 ± 0.454 | 9.54 / 12.10 / 11.87 | 0 / 5 / 5 |

HD95 is "nan" when the prediction or the reference has no voxel of that region; those scans are left out of the HD95
mean. The HD95 here comes from the project's own function (`src/bmts/evaluation/metrics.py`), which gives shorter
distances than the MONAI function used for the Milestone 2 numbers, so compare HD95 only within this table.

![Dice per scan, by group and region](figures/final_test_dice_boxplots.png)

### Group A: pass rule (fixed in the plan before the run)

| | WT | TC | ET |
| --- | --- | --- | --- |
| Final test | 0.930 | 0.907 | 0.867 |
| Validation (M2-T04) | 0.935 | 0.917 | 0.872 |
| Gap | −0.005 | −0.010 | −0.005 |

Every region is within the allowed margin of the validation score, and the mean of the three (0.901) is above the 3D
U-Net baseline (0.765). **The pass rule is passed.** Groups B, C, D1 and D2 have no pass or fail: the plan reports
their scores and the gap to group A.

### Group B: UTSW-Glioma

- 625 patients in the split; 362 have an expert-corrected mask (`rtumorseg_manual_correction`).
- **268 not scored**, as the plan says: 263 have no expert-corrected mask and 5 have the undocumented label 5
  (`B/excluded.csv`).
- **241 patients** have only labels 0, 1, 2 and 4 and are scored on all three regions (the table above).
- **357 patients** (the 241 plus the patients with the undocumented label 3) are scored on the whole tumor only:
  WT Dice **0.901 ± 0.112** (`wt_only_table` in `B/summary.json`).
- TC and ET are split in two: the medians are 0.925 and 0.910, but 68 of the 241 patients have a TC Dice below 0.1
  (56 for ET), which pulls the means down.

### Groups D1 and D2: by visit

D2, RHUH-GBM (visit 0 = before surgery, 1 = early after surgery, 2 = follow-up):

| Visit | Scans | WT | TC | ET |
| --- | --- | --- | --- | --- |
| 0 | 6 | 0.972 | 0.971 | 0.946 |
| 1 | 6 | 0.585 | 0.006 | 0.011 |
| 2 | 6 | 0.826 | 0.710 | 0.708 |

D1, MU-Glioma-Post (every visit is after treatment):

| Timepoint | Scans | WT | TC | ET |
| --- | --- | --- | --- | --- |
| 1 | 29 | 0.776 | 0.516 | 0.666 |
| 2 | 23 | 0.814 | 0.613 | 0.781 |
| 3 | 19 | 0.690 | 0.398 | 0.507 |
| 4 | 14 | 0.842 | 0.551 | 0.638 |
| 5 | 11 | 0.816 | 0.532 | 0.718 |
| 6 | 14 | 0.683 | 0.394 | 0.471 |

Before surgery the model is as good as on BraTS; just after surgery it misses the tumor core almost completely. The
model was trained only on untreated tumors.

## How it was run

| Group | Date (2026) | Where | Note |
| --- | --- | --- | --- |
| CHECK | 1 Dec | Colab T4 | Raw-archive path on 10 BraTS validation patients: matches the earlier dry run (largest Dice difference 0.00005) |
| A | 2 Dec | Colab T4 | |
| C | 2 Dec | Colab T4 | |
| D1 | 2 Dec | Laptop GPU | Started on Colab, but the session had no GPU and stopped before any prediction; continued on the laptop with `--resume` (same code, plan and checkpoint) |
| D2 | 2 Dec | Laptop GPU | |
| B | 3 Dec | Colab T4 | |

`run_meta.json` in each folder records the date, code commit, plan commit, checkpoint SHA-256, split file SHA-256 and
the file and label rules of the group.

## Files

| File | What it holds |
| --- | --- |
| `<group>/summary.json` | Means, standard deviations, nan counts, the five lowest scans per region, excluded counts; group A also has the pass rule, group B the WT-only table |
| `<group>/per_case.csv` | Dice and HD95 per scan and region |
| `<group>/excluded.csv` | Every scan that was not scored, with the reason (empty for A, C, D1 and D2) |
| `<group>/run_meta.json` | How the group was run (see above) |
| `figures/` | Dice per scan (box plots) and mean Dice per group |

The predicted masks stay in the shared Drive folder (`BrainMRI_Data/runs/M5-T02/<group>/predictions/`); no scans or
masks are stored in the repository.

The runner (`scripts/final_test.py`) was written by Hagar Aiman; the Colab notebook and the runs were done by Mohamed
Tagy.
