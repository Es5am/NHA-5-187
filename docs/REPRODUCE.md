# Reproduce the results (M5-T05)

This page says how to rerun the main results of the project and how to check that they match.
Research prototype only: these are scores on public datasets, not clinical performance.

## 1. The main results

| Result | Where it comes from | Expected value |
| --- | --- | --- |
| nnU-Net (seg-model v1) on the 188 BraTS 2021 validation patients | `docs/TRAINING_NNUNET.md`, `results/M2-T04/` | Dice WT 0.935, TC 0.917, ET 0.872 (mean 0.908) |
| 3D U-Net baseline (EXP-0001) on the same patients | `docs/TRAINING_BASELINE.md` | Dice TC 0.717, WT 0.848, ET 0.728 (mean 0.765) |
| Final test, groups A to D2 (M5-T02) | [`results/M5-T02/`](../results/M5-T02/README.md) (`summary.json` per group, in the repository) | Group A: Dice WT 0.930, TC 0.907, ET 0.867, pass rule passed (rule: each region at least the validation value minus 0.03, and the mean of the three above 0.765, `TEST_PLAN.md` section 5). B, C, D1, D2 are reported separately and never merged; their numbers are in the M5-T02 README |

## 2. What you need

- **The code**: `git clone https://github.com/nhahub/NHA-5-187.git`, then `git checkout c6db7a8` (locked code `e71e1c6`, plan commit `e698951`).
- **A GPU**: a Colab T4 was used. CPU is possible for a few scans but very slow.
- **Python 3.13** and the pinned packages: `pip install -r environment/requirements-repro.txt`.
- **Access to the shared folder `BrainMRI_Data`** (Google Drive). It holds what the public repository cannot:
  `qc/split_v1.csv`, the nnU-Net checkpoint under `runs/M2-T04_nnunet/nnUNet_results/`, and the raw archives under `raw/`.
  The code checks the checkpoint SHA-256 (`7dcb450b...f5e0`) on every run and the split-file SHA-256 (`a11d0ab1...acedc`)
  in final mode, so a wrong file stops the run.

## 3. The check anyone can run (about 25 minutes on a T4)

The final test itself ran **once** per group by design: the script refuses to write into a group folder that already exists.
To check that your setup gives the same numbers, run the dry run on 10 unlocked validation patients, read from the raw BraTS archive:

```bash
export PYTHONPATH=$PWD/src
python scripts/final_test.py \
  --split-csv      $BASE/qc/split_v1.csv \
  --nnunet-results $BASE/runs/M2-T04_nnunet/nnUNet_results \
  --work-dir       /content/nnunet_work \
  --processed-root /content/processed \
  --out-dir        $BASE/runs/M5-T02/check_$(date +%Y%m%d_%H%M) \
  --dataset brats2021 --split val --from-raw --limit 10
```

Use a new, empty `--out-dir` every time. In a folder that already has a `per_case.csv`, the script keeps the patients
already scored and does not score them again, so the check would only compare old numbers with themselves.

Then compare `per_case.csv` of your run with `runs/M5-T02/dryrun_brats2021_val/per_case.csv`. The largest Dice difference
must be below 0.001 (this is what cell 4 of `notebooks/11_m5_t02_final_test.ipynb` checks). The easiest way is to run that
notebook with `GROUP = "CHECK"` on a Colab T4: it does all of the above.

`BASE` is the `BrainMRI_Data` folder, `/content/drive/MyDrive/BrainMRI_Data` in Colab. Without `--tar`, the code reads the raw archive
from the Colab path in `bmts.data.cleaning.standardize.TARS`; pass `--tar <file>` to read it from somewhere else.

## 4. Checking the final-test results without rerunning them

The final-test files are in the repository: `results/M5-T02/<group>/` has `per_case.csv`, `excluded.csv`, `summary.json` and `run_meta.json`
for groups A, B, C, D1 and D2, so nobody needs Drive access to check the numbers.
`run_meta.json` records the code commit (`c6db7a8`), the plan commit (`e698951`), the checkpoint SHA-256 and the split-file SHA-256.
To check a number, recompute the mean of a column of `per_case.csv` and compare it with `summary.json` and the table in `results/M5-T02/README.md`.
For group B, first keep only the rows where `table` is `main`: the file also has the patients scored on the whole tumor only.
The predicted masks stay on Drive (`BrainMRI_Data/runs/M5-T02/<group>/predictions/`).

## 5. Randomness

The 3D U-Net baseline sets `seed: 42` in `configs/training/EXP-0001.yaml` (`set_determinism`). The patient split is fixed in `split_v1.csv`.
Prediction with the nnU-Net checkpoint has no training randomness, but it uses the default mirroring, the same as `TEST_PLAN.md` section 1.
GPU results can differ in the last digits between GPU types, which is why the check allows 0.001.

## 6. Known limits

- Groups D1 and D2 were run on a laptop GPU and the other groups on a Colab T4 (see the table in `results/M5-T02/README.md`), with the same code, plan and checkpoint. Only the 10-patient check (largest Dice difference 0.00005 against the earlier dry run, 1 Dec 2026) was compared across runs.
- The package versions above come from the Colab session of 4 Dec 2026. Colab updates its packages over time, and `run_meta.json` does not store the torch version, so these may differ from the exact versions of the first runs. The check in section 3 is the test that they do not matter.
- `docker-compose.yml` uses torch 2.11.0 for the app, the version that exported the TorchScript model; that is a different environment from this one.
- The data, the checkpoint and the split file are not in the public repository, so outsiders cannot rerun anything without Drive access.
