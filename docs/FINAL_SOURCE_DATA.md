# Guide to the experimental results

[Download the archive (ZIP)](../source-data_supplement.zip?raw=true)
and open `source-data_supplement_unpacked/`. Start with
`primary_subject_risk.csv` for the six rows in the [README](../README.md#results).

## Files and protocols

| Analysis | Files | What to look for |
|---|---|---|
| Subject cross-validation | `subject_cv_all.csv` (462 rows) | Read `kind` together with `calibration_budget`. The 30% saving target and the primary accuracy-gap limit select different policies. |
| DVS official split | `dvs_official_all.csv` (322 rows) | The 5,280 evaluations reuse 264 recordings from six subjects. The `Class_*`, `History_*` and `HistoryClass_*` rows describe exploratory 756-parameter models. |
| Variation across subjects | `*_primary_per_subject.csv`, `*_primary_pooled.csv`, `primary_subject_risk.csv` | Compare pooled results with individual subject gaps and sample counts. The primary policy maximizes saving under a calibration gap of at most 1 pp. |
| Policy and feature ablations | `final_policy_source_workbook.xlsx`, `final_core13_policy_and_masks.csv` | The workbook retains full precision. The `view` column distinguishes `own_development_q` from `fixed_reference_q`. |
| Checkpoint fallback | `checkpoint_fallback_source.xlsx`, `checkpoint_fallback.csv` | When development data contained no positive examples, the policy fell back to full-stream inference. |
| Hardware measurements | `hardware_all_budgets.csv` (132 rows), `hardware_budget20_full_precision.csv` (24 rows), `HARDWARE_FINAL_SUMMARY_20261027.txt` | The full table covers saving targets of 10%, 20%, 30% and 40%. The smaller table gives the 20% results at full precision. |
| Protocols and selections | `Matched-evaluation-evidence.zip` | The `01_subject_cv` and `03_DVS_official_test` folders contain fold records, including `gate/calibration_curves.csv` and `gate/SELECTIONS_FROZEN.json`. |

## Reading the tables

- `gap_pp` is full-stream accuracy minus early-exit accuracy, in percentage
  points. A negative gap means early exit improved accuracy.
- In `subject_cv_all.csv`, saving targets are fractions (0.1, 0.2, 0.3, 0.4)
  and accuracy-gap limits are in percentage points (0.25, 0.5, 1).
  `realized_outer_saving_pp` stores the percentage of valid bins skipped.
- In the final policy export, `full_accuracy`, `early_accuracy` and
  `time_saving` are fractions between 0 and 1.
- The harmful-exit frequency uses recordings correctly classified at the
  natural endpoint as its denominator.
- Hardware latency covers the interval from host input to result. Energy
  measures GPU-board consumption with inputs already on the GPU. The two
  measurements cover different parts of inference.
- `energy_round_min_pct` and `energy_round_max_pct` are the minimum and maximum
  across three repeats.

## Interpreting the comparisons

The fitting, calibration and held-out subjects play different roles. A limit
on the calibration gap does not guarantee the same gap for held-out subjects.
Check the per-subject rows for harmful and beneficial exits and for the
largest accuracy gaps.

The comparison rules use the same prediction histories. Adaptations of
published rules do not establish end-to-end reproduction of the original
implementations. A reduction in time bins does not directly measure latency
or energy. The energy ranges describe the three observed repeats.

## Public data

This edition retains the original result tables and workbooks. The protocol
records use experiment labels in place of local paths. Protocol identifiers
refer to the original runs. The public copy omits process records and
editorial notes. See [Data and weights](../DATA_AND_WEIGHTS.md) for details
on the inputs needed to repeat the study.
