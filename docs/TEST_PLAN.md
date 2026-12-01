# Final test plan (M5-T01)

**Status: LOCKED on 2026-12-01 (section 7).**
After the lock, nobody changes the rules below. Any later change is written in the "Amendments" table, with the date and the reason, and the original text stays as it is.

Written by: Yasmin Mahmoud (helper: Alaa Emad). Reviewed by: Mohamed Tagy.

This plan is written **before any result on the locked test data has been seen**.

## 1. What is tested

| Item | Value |
| --- | --- |
| Model | seg-model v1 (nnU-Net `3d_fullres`, trainer `nnUNetTrainer_50epochs`, fold 0) |
| Checkpoint | `checkpoint_best.pth`, SHA-256 `7dcb450bf5455a0c62c9e1b368ee6341c687f555528d5ed3cd3399d88ea0f5e0` (the value in `models/registry/seg-model/v1/manifest.json`) |
| Code version | commit hash: `e71e1c6859f1e81a7b0d0d2f6b967690e4970a30` (`scripts/` and `src/` must be identical to this commit for the final run) |

The model is **not retrained, tuned or changed** after this plan is locked.

## 2. Which data

| Group | Data | Size | Used for |
| --- | --- | --- | --- |
| A. Locked test | BraTS 2021 patients with `split = test` in `BrainMRI_Data/qc/split_v1.csv` | 188 patients (split 875 / 188 / 188, fixed seed) | Main score |
| B. External A | UTSW-Glioma (`split = external`), only the 362 patients with an expert-corrected mask | 241 patients for WT, TC and ET; 357 patients for WT only | Does the model work in another hospital? |
| C. External B | BraTS-Africa (`split = external`) | 146 patients | Does the model work on another population? |
| D1. Post-treatment | MU-Glioma-Post (`split = test`) | 30 patients, all their scans | Segmentation score on post-treatment scans |
| D2. Longitudinal | RHUH-GBM (`split = test`) | 6 patients, all their scans (very small, read with care) | Segmentation score on pre- and post-operative scans |

The patient numbers come from `BrainMRI_Data/qc/split_v1.csv`. The manifests in the repository list one more patient for UTSW (626) and for Africa (147); the split file is the one that counts. The split file has 1,087 locked rows. That is 188 + 146 + 625 = 959 patients plus about 128 scans of the 36 MU and RHUH test patients. The exact number of scans is printed when the test is run. Not all of them are scored, see the UTSW paragraph below.

UTSW: 263 of the 625 locked UTSW patients have only an automatic FeTS mask ("Manually Refined Segmentation" = No in the TCIA metadata) and are not scored. For the 362 expert-corrected patients the reference mask is `rtumorseg_manual_correction.nii.gz`. The published description gives three regions but not the label numbers. The 241 masks that use only labels 0, 1, 2 and 4 (4 = ET) are scored for WT, TC and ET. 116 masks also contain label 3 and 5 contain label 5, whose meaning is not documented. The 357 masks without label 5 are scored for WT only, with WT = labels 1, 2, 3 and 4. The 5 masks with label 5 are not scored. The patients are chosen from the `label_values` column of `data/manifests/utsw_manifest.csv` before any prediction is made, and the numbers of patients not scored are reported with the reason. The images are the FeTS-processed files `brain_t1`, `brain_t1ce`, `brain_t2` and `brain_flair` (`.nii.gz`), the images the masks were drawn on; the `*_ants` variants are not used.

The file and label rules of every group (reference mask, image files, label rules) are written in `GROUPS` in `scripts/final_test.py`, so the code version in section 1 covers them. In the final run they cannot be changed from the command line.

Rules:
- Only patients marked locked in `split_v1.csv` (`test`, `external` or `lockbox = True`) are used here. They were never used for training, validation or tuning.
- Patients who are in BraTS 2021 are not allowed in the external groups. This was checked at the source level in `docs/dataset_research.md`: UT Southwestern is not a BraTS 2021 contributing site, and BraTS-Africa, MU-Glioma-Post and RHUH-GBM are independent of the BraTS 2021 sources. The overlap columns of `unified_subject_index.csv` are empty for these datasets, so they are not used. As an extra check, no file of UTSW, BraTS-Africa, MU-Glioma-Post or RHUH-GBM (10,783 files in their manifests) has the same SHA-256 or MD5 as a BraTS 2021 file (checked on 2026-12-01). This only finds byte-identical files.
- A scan is left out only when it has no expert mask, its mask has an undocumented label (UTSW label 5, see above), or a file cannot be read (checksum or cleaning fails). Every left-out scan is listed in `excluded.csv` with the reason. A flag in the error column of a manifest (for example `unreadable: HeaderDataError` for BraTS 2021) is not a reason to leave a scan out: the same flag is on training and validation files that were cleaned without errors. The number of flagged files is saved with the results.
- Each group is scored on its own. The groups are **never merged into one number**. For D1 and D2 every scan that has an expert mask is scored, and we report both the number of patients and the number of scans.
- The MU-Glioma-Post and RHUH-GBM patients with `split = train` or `val` were used for development, so they are **not** part of this test. All scans of one patient are always in the same group.
- The validation patients (188) and the training patients are **not** part of this test.
- In MU-Glioma-Post, label 4 is the resection cavity (the space left by surgery). It is kept and belongs to none of WT, TC and ET.

## 3. Which scores

For each patient and for each of the three regions:

| Region | Labels |
| --- | --- |
| WT (whole tumor) | 1, 2, 3 |
| TC (tumor core) | 1, 3 |
| ET (enhancing tumor) | 3 |

- **Dice** (higher is better, 1 = perfect).
- **HD95** (95th percentile Hausdorff distance, in mm, lower is better).
- Both are computed with the project functions in `src/bmts/evaluation` (already checked against MONAI in M2-T02).

Empty regions (decided now, before the test):
- Both masks empty: Dice = 1 and HD95 = 0.
- Only one mask empty: Dice = 0 and HD95 is `nan`.
- The average of HD95 ignores `nan`, so we **also report how many patients had `nan`**, per region and per group. These are cases where the model missed a region or invented one, and they must not stay hidden.

What we report for every group: mean and standard deviation of Dice and HD95 for WT, TC and ET, the number of patients, the number of `nan` cases, and the 5 worst patients per region (patient ID and score). The 5 worst are the 5 scans with the lowest Dice in that region; in D1 and D2 one patient can appear more than once.

For UTSW there are two tables: WT, TC and ET on the 241 patients, and WT only on the 357 patients.

## 4. How many times

- The final test is run **once**, by M5-T02, with `allow_lockbox=True`, one group per session.
- If a session is interrupted (for example a Colab disconnect), the same run continues with the same code and plan (`--resume`). No finished result is discarded or recomputed. This is not a re-run.
- If it crashes or the numbers are clearly wrong because of a **bug** (not because the scores are low), it may be re-run after the bug is fixed. This is written in the Amendments table with the reason.
- Low scores are **not** a reason to change the model or the plan and run again.

## 5. What counts as a good result

Fixed now, before any result is seen. The margins below are our own choice, not a published standard.

| Group | Pass rule |
| --- | --- |
| A (locked BraTS test) | Mean Dice of each region (WT, TC, ET) is at most **0.03** below its validation value (WT 0.935, TC 0.917, ET 0.872), **and** the mean of the three is above the 3D U-Net baseline (0.765) |
| B, C, D1, D2 (external, post-treatment, longitudinal) | **No pass or fail.** We report the scores and the gap to group A. Group D2 has only 6 patients, so it is shown as a table of single results. We expect them to be lower, and a lower score is a finding, not a failure. |

For reference: validation scores come from the 188 validation patients. The checkpoint was selected using the validation fold, so the validation numbers are somewhat optimistic.

## 6. Not part of this plan

Volumes, radiomics, confidence maps and the web app are tested in their own tasks and are not pass or fail here.

## 7. Lock

| Item | Value |
| --- | --- |
| Date locked | 2026-12-01 |
| Plan commit hash on `main` | `e6989510885868242b2a182bc297d30656766a2d` (the commit that locked this plan) |
| SHA-256 of `split_v1.csv` | `a11d0ab1b19ebfa9845970b2532f50a184da43ec91fbda2c4a640c1cee5acedc` |
| Approved by | Mohamed Tagy, 2026-12-01 |

## 8. Amendments (after the lock)

| Date | What changed | Why | Approved by |
| --- | --- | --- | --- |
| | | | |
