# ARC-Stop

ARC-Stop decides when a frozen spiking neural network can stop processing an
event stream. It learns to flag harmful exits, where the current prediction is
wrong but the prediction at the natural endpoint would be correct.

[Download the experimental results (ZIP)](source-data_supplement.zip?raw=true) ·
[Guide to the result tables](docs/FINAL_SOURCE_DATA.md) ·
[Reference implementation](arc_stop/core13.py)

## How it works

Core13 extracts 13 features from the output history observed so far. A
649-parameter network scores each eligible prefix. ARC-Stop returns the current
prediction when two consecutive scores are at or below the threshold and both
steps predict the same class. Otherwise, processing continues until the next
decision or the natural endpoint.

The [Core13 feature definitions](docs/CORE13_FEATURE_CONTRACT.md) cover the two
time features, seven cumulative statistics and four comparisons between current
and cumulative predictions. The score ranks prefixes by risk and does not give
a calibrated probability.

## Datasets

Use the links below to obtain the original event recordings from the dataset
providers. The results archive contains evaluation tables and protocol records.

| Dataset | Source | Label in the results |
| --- | --- | --- |
| DVS128 Gesture | [IBM Event Camera Data](https://ibm.biz/EventCameraData) | DVS |
| THU-EACT-50 | [THU-EACT-50 project](https://github.com/lujiaxuan0520/THU-EACT-50) | THU |
| DailyAction-DVS | [DailyAction-DVS project](https://github.com/qianhuiliu/SNN-action-recognition) | DailyAction |

## Results

The table shows subject cross-validation results for Core13 trained to identify
harmful exits. On each calibration split, we selected the policy that saved the
most time bins while keeping the accuracy gap within one percentage point.
The gap on held-out subjects can exceed that limit.

| Dataset | Backbone | Recordings | Subjects | Saving (%) | Accuracy gap (pp) | Harmful exits / Full-correct (%) |
|---|---|---:|---:|---:|---:|---:|
| DVS | SDT | 967 | 23 | 65.42 | 3.00 | 4.45 |
| DVS | full-SEW | 967 | 23 | 55.66 | 2.07 | 4.39 |
| DailyAction | SDT | 1080 | 12 | 26.49 | 0.83 | 1.18 |
| DailyAction | full-SEW | 1080 | 12 | 25.04 | 1.30 | 2.09 |
| THU | SDT | 8499 | 85 | 35.39 | 1.15 | 1.54 |
| THU | full-SEW | 8499 | 85 | 26.66 | 1.13 | 1.71 |

**Saving** measures the percentage of valid time bins skipped. **Accuracy gap**
is full-stream accuracy minus early-exit accuracy in percentage points.
**Harmful exits** are counted relative to recordings classified correctly at the
natural endpoint. Both backbones use the same recordings.

These six rows come from `primary_subject_risk.csv` in
[`source-data_supplement.zip`](source-data_supplement.zip?raw=true).
The [data guide](docs/FINAL_SOURCE_DATA.md) also covers the separate 30% saving
target, DVS official split, ablations and hardware measurements.

## Run the reference tests

From the repository root, install the dependencies and run the tests.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and require no dataset downloads. They cover the
feature extractor, scoring network and stopping rule.

## What is included

The repository contains the [Core13 controller](arc_stop/), [tests](tests/)
and [evaluation records](docs/FINAL_SOURCE_DATA.md). See
[Data and weights](DATA_AND_WEIGHTS.md) for the inputs required to reproduce
the experiments.

The datasets are subject to their providers' terms. The authors have not
specified a license for the code.
