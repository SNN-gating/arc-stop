# Data and weights

## Original recordings

The three datasets are available from their providers. Follow the access
instructions on each project page.

- [DVS128 Gesture](https://ibm.biz/EventCameraData)
- [THU-EACT-50](https://github.com/lujiaxuan0520/THU-EACT-50) (standard split)
- [DailyAction-DVS](https://github.com/qianhuiliu/SNN-action-recognition)

## Evaluation data

[Download the results archive](source-data_supplement.zip?raw=true) for
subject cross-validation tables, DVS official-split results, per-subject
outcomes, policy comparisons and hardware measurements.
The [data guide](docs/FINAL_SOURCE_DATA.md) describes each file and its units.

Subject keys follow the dataset conventions. A recording can appear in multiple
evaluations with different weights, rotations or backbones. Count it once when
reporting the number of unique recordings.

## Model weights and reproducibility

The reference implementation and synthetic tests run without pretrained weights.
The checkpoint tables describe model comparisons. They do not include the
trained models. Repeating the full study requires additional training inputs,
recognizer weights, training logs and raw hardware traces.
