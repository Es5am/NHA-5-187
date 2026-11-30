# M4-T06 results: review of the web app (local Docker and Azure)

Tester: Hagar. The same table is shared with the team for approval.

> Research prototype for decision support. These are test results of the app on public datasets, not clinical performance.

## Summary

The app was tested end to end on a local laptop with Docker (CPU only) and then on Azure. Measured sizes match the M3 results (one scan within 1%; over time, the largest gap is under 1 cm³, in one tumor core), error messages are clear, the yellow warning for mixed scans works, and no uploaded scans are kept. Two first tries failed because of the test setup (wrong input files, an old container) and passed on retest. One app problem was found during the review (check 22: switching between the two parts lost the uploaded files); it was fixed and passed on retest, both on the local app and on the updated Azure app (A6).

- **Environment:** Windows, Docker Desktop, CPU only (`device: cpu`, `tta_enabled: false`). Code at commit `b02d66b` (latest upstream/main) for the retest; the fix for check 22 is in commit `53edd72`.
- **Test data:** BraTS2021_00110 (validation patient) and RHUH-0002 (visits 0, 1, 2), both from `BrainMRI_Data/demo_cases`.
- **Score:** local checks 1 to 22: 21 Pass, 1 Not seen. Azure checks A1 to A6: 6 Pass.

## Local (Docker)

| # | Check | Result | Note |
| --- | --- | --- | --- |
| 1 | Health endpoint | Pass | `status: ok`, `export_manifest_exists: true`, `results_kept_minutes: 60.0`, device cpu |
| 2 | "Check the connection" | Pass | "The analysis service is ready." |
| 3 | File type matching | Pass | All four files went to T1, T1ce, T2 and FLAIR correctly |
| 4 | Measure one scan vs M3-T01 | Pass (after retest) | First try: Fail, wrong input files (Drive folder error, not an app problem). Retested with the files in demo_cases: Pass, 91.0 / 14.7 / 14.6 cm³ vs 90.8 / 14.7 / 14.6, 54.9 s on CPU |
| 5 | Slices, outline, legend | Pass | Outline on the tumor, legend explains the colors, outline turns off and on |
| 6 | Error: only 3 files | Pass | "Missing: FLAIR. Please add the missing files." |
| 7 | Error: same file twice | Pass | "The same file was chosen twice. Each of the four kinds of image needs its own file." |
| 8 | Error: .txt file | Pass | Upload box refused it |
| 9 | Error: .txt renamed to .nii.gz | Pass | "The scan could not be analyzed. Check that the four files belong to the same scan and are MRI files in .nii or .nii.gz format." |
| 10 | Error: service stopped | Pass | "The analysis service could not be reached. Please check that it is running." |
| 11 | Files from two different scans | Pass (after retest) | First try (old container, same-prefix names): no warning, sizes 104.0 / 14.0 / 13.9. Retest on commit `b02d66b` with BraTS2021_00110 (T1, T1ce, T2) + RHUH-0002 visit_0 FLAIR: yellow warning appeared and listed all four file names. Wrong sizes with mixed files remain the known limit |
| 12 | Privacy: uploaded scans deleted | Pass | `find /outputs -name inputs` printed nothing |
| 13 | Privacy: old results deleted | Pass | With `API_KEEP_MINUTES=1`, only the second scan's folder remained. Change undone, not committed |
| 14 | Compare 3 scans vs M3-T02 | Pass | Whole area 31.9 / 47.2 / 23.6 vs 31.7 / 46.8 / 22.6. Core 2.6 / 29.3 / 10.6 vs 2.5 / 28.6 / 9.6. Largest gap: core in Scan 3, 10.6 vs 9.6 (about 10%, but under 1 cm³). Other gaps within about 4% |
| 15 | Table, chart and sentences agree | Pass | All six "grew by / shrank by" sentences match the table and chart |
| 16 | "too small before to give a percentage" | Not seen | Not seen with this patient (smallest earlier volume 2.2 cm³). The rule is also covered by the automatic tests in `tests/test_web_interface.py` |
| 17 | Same scan name twice | Pass | "Each scan needs a different name." |
| 18 | Screen 1366×768 and 125% zoom | Pass | Sizes, legend and the doctor message are readable |
| 19 | Legend colors and areas in words | Pass | Every color and area is also explained in words |
| 20 | Error messages say what and what to do | Pass | The "service could not be reached" message is a bit general: it does not say what to do next |
| 21 | Test with a person outside the team | Pass, with feedback | Measured a demo scan without help in about 4 minutes in total (analysis 46.5 s). Did not get stuck at any point. Feedback: see below |
| 22 | Switch between "Measure one scan" and "Compare scans" and back | Pass (after fix) | First version: after switching to the other part and back, the uploaded files were gone and the slice went back to the middle (found by Mohamed). Fixed in commit `53edd72`: the two parts are now tabs and keep their files, results and slice; moving the slider redraws only the pictures. Retested with the real app on the local Docker setup: the files, the sizes and the slice were kept and nothing was analyzed again |

### Feedback from the person outside the team (check 21)

- The measurements section is clear ("nice").
- Switching between images works well.
- The "Technical details" are not understandable for a non-expert.
- Felt it needs more detail, or that the tool may be meant for a doctor rather than a patient.

## Azure

| # | Check | Result | Note |
| --- | --- | --- | --- |
| A1 | Check the connection | Pass | "The analysis service is ready." Opened quickly, no waiting |
| A2 | Measure one scan (BraTS2021_00110) | Pass | 91.0 / 14.7 / 14.6 cm³, same as the local run and M3-T01. Time taken 50.9 s (case_1b38ce1cdf12), faster than the expected 1.5 min |
| A3 | Error: only 3 files | Pass | Same message as local |
| A4 | Error: same file twice | Pass | Same message as local |
| A5 | Error: .txt + fake .nii.gz | Pass | Upload box refused .txt. Fake file gave the same "could not be analyzed" message as local |
| A6 | Switch between the two parts and back (check 22) | Pass | Retested on the updated Azure app (rebuilt from commit `53edd72` or newer): the files, the sizes and the slice were kept after switching tabs and back, and nothing was analyzed again |
