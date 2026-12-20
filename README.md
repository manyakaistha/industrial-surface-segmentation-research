# Industrial surface defect segmentation

**Locate and outline defects in steel-strip images using deep learning.**

This project studies automated visual inspection for industrial materials. Given an image of a steel strip, the system predicts which of four defect types are present and marks the pixels belonging to each defect. The goal is to identify the defect's location and extent, including small or low-contrast regions that are difficult to distinguish from normal steel texture.

The work covers dataset analysis, segmentation model training, teacher-student learning, model combination, and the final conversion of predictions into defect masks. This repository contains selected Python implementations, an evidence-linked research report, and reproducible result figures.

## At a glance

| | Project summary |
| --- | --- |
| **Task** | Pixel-level segmentation of four defect classes, `defect_a` through `defect_d`; an image can contain several defect types |
| **Data** | 11,393 labeled training images and 3,000 test inputs, each 800 × 128 pixels |
| **Main challenges** | Sparse defect pixels, rare classes, small defects, a train/test source mismatch, and false-positive predictions on clean steel |
| **Approach** | Preserve image geometry, improve input scale, combine complementary segmentation models, and calibrate the final masks |
| **Best recorded result** | **0.77353 public competition score**, selected submission `58757663`; higher is better |
| **Stack** | Python, PyTorch, timm, segmentation-models-pytorch, OpenCV, NumPy, Matplotlib, and uv |
| **Release** | Training, distillation, inference, six model configurations, tests, result tables, and a technical report |

The score is the organizer's weighted segmentation measure. It evaluates an undisclosed public subset of the test inputs, and its exact implementation is unpublished. The [report](docs/REPORT.md) records the submission evidence and explains the limits of the result. Dataset counts and source composition are documented in the [data summary](evidence/domain_and_dataset_summary.csv).

## What was built and why

### 1. A data and validation workflow suited to the test images

The training data contained two visually different sources. Much of it matched downscaled Severstal images, while almost all test inputs were classified as the other source. A mixed validation score could therefore favor a change that helped the less relevant source.

The work identified this mismatch and used held-out `other` strips to guide model selection. It also checked class imbalance, mask overlap, image geometry, and repeated defect patches across folds. Those checks informed the training choices and exposed limits in the independence of local validation.

### 2. Segmentation models that preserve small-defect detail

The training pipeline preserves the wide strip aspect ratio. Models enlarge the image internally by 2×, then return predictions to the original 128 × 800 pixel grid. This changes the scale at which pretrained models process defects while keeping labels and exported masks at their native resolution.

The study progressed from convolutional models to transformer and hybrid encoders. The final generation, called Gen-3 in the report, used ConvNeXtV2-Base and CAFormer-M36 with UPerNet, MiT-B5 with SegFormer or UPerNet, and HRNet-W48 with FPN. The purpose was to combine models with complementary errors, rather than rely on one architecture.

The released training code includes distributed training, mixed precision, gradient accumulation, checkpointing, and selection between current and exponentially averaged model weights.

### 3. Teacher-student learning and targeted augmentation

Knowledge distillation uses a stronger teacher's predictions as training targets for another model. The project compared hard pseudo-labels, which assign a definite class, with soft targets, which retain the teacher's probability for each class at each pixel.

Gen-3 used calibrated soft targets to retain uncertainty around boundaries and rare defects. It also pasted labeled defect regions from the training fold onto test-image backgrounds through RectPaste augmentation. This exposed training examples to the test-like steel texture while keeping the pasted defect labels known.

This is a **transductive** setup: unlabeled test images participated in training through teacher targets and augmentation. It is not an evaluation on completely untouched inputs. Soft distillation, RectPaste, averaged weights, the loss, and model families changed together, so their individual contributions cannot be separated from these experiments.

### 4. A final prediction pipeline with separate presence and shape decisions

A false positive on a clean image and an inaccurate boundary around a real defect are different errors. The final pipeline treated them separately:

1. Combine model probabilities to decide whether each defect class is present.
2. Use a different blend to estimate the shape of each present defect.
3. Calibrate the pixel probabilities and select mask pixels using an expected-Dice rule, which estimates the mask size that best balances missed and extra pixels.
4. Fill interior holes where specified and export masks in the competition's run-length encoding format.

The submission builder checks probability-map hashes, image ordering, tensor shapes, and the output template. This connects the selected research recipe to a defined input and output contract.

## What improved the results most?

The largest adjacent increase in the recorded ensemble results came from **adding SegFormer to the CNN ensemble**. The strongest later sequence combined **2× input models, ensemble expansion, and expected-Dice mask decoding**.

| Recorded change | Public score before | Public score after | Increase |
| --- | ---: | ---: | ---: |
| Add SegFormer to the CNN ensemble | 0.69841 | 0.72042 | **+0.02201** |
| Expand EfficientNet-B2 to five folds | 0.66025 | 0.67803 | +0.01778 |
| Add EfficientNetV2-S fold 0 | 0.67985 | 0.69297 | +0.01312 |
| Introduce the two-family 2× input blend | 0.72457 | 0.73763 | +0.01306 |
| Use expected-Dice mask decoding | 0.74591 | 0.75398 | +0.00807 |

![Largest recorded gains and selected research phases](figures/fig06_strategy_gains.png)

These comparisons come from 76 archived ensemble submission records, with one submitted artifact at each endpoint. The ranking excludes diagnostic probes, standalone single-model trials, and unsupported early scores. Public feedback repeatedly guided recipe selection; these are observed recipe differences without seed replication or isolated causal attribution. [Submission pairs and analysis](docs/REPORT.md#11-which-steps-gave-the-largest-gains) accompany the [reproducible comparison table](evidence/strategy_gains.csv).

### Best final strategy

The best tested recipe combined the earlier ensemble with ten Gen-3 checkpoints. It used **32% earlier ensemble + 68% Gen-3 for presence** and **12% earlier ensemble + 88% Gen-3 for mask shape**, followed by class-specific calibration and expected-Dice decoding. This produced the recorded **0.77353** public score for submission `58757663`.

The practical conclusion was to improve the probability maps through input scale and model diversity, then improve how those probabilities become masks. The best final result retained both generations of models and tuned presence and shape separately. The [strategy conclusions](docs/REPORT.md#12-what-was-the-best-strategy) and [exact inference recipe](docs/FINAL_RECIPE.md) give the reasoning and full weights.

### Findings that changed the direction of the work

- **More hard pseudo-label distillation did not reliably help.** Gen-2 produced mixed local results and only a small public improvement for one selected replacement.
- **Calibration could be mistaken for a student-model gain.** Applying the same calibration to parent models removed the apparent advantage of some students. The report includes that matched control.
- **A local improvement could fail on the public score.** Some connected-component pruning rules improved local folds but hurt the submitted result. They were excluded from the selected recipe.
- **The Gen-3 result supports the combined approach.** It does not establish which individual training change was responsible for the gain.

## Explore or run the project

### Reproduce the public analysis

Python 3.10 or later and [uv](https://docs.astral.sh/uv/) are required. No competition data or model weights are needed to verify the published tables and regenerate the figures:

```bash
uv sync --locked
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/make_figures.py
```

To rebuild the gain ranking from the released score ledger:

```bash
uv run --locked python scripts/summarize_gains.py
```

### Train models or predict a defect mask

These paths require authorized competition data and external model or teacher artifacts. The supplied training configurations were used with two CUDA GPUs; batch sizes need adjustment for other hardware. Checkpoint inference supports CPU, CUDA, and Apple Silicon MPS.

With your own trained checkpoint and an authorized strip image, single-image inference writes per-class masks as RLE strings and pixel counts:

```bash
uv run --locked python -m src.predict \
  --checkpoint artifacts/best.pt \
  --image data/public/test/example.jpg \
  --hvflip --defaults \
  --output outputs/prediction.json
```

See the [reproducibility guide](docs/REPRODUCIBILITY.md) for dataset layout, teacher construction, training commands, and final submission assembly.

## Code and research artifacts

| Location | What to inspect |
| --- | --- |
| [`src/data/`](src/data/) | Image loading, normalization, sampling, RLE masks, pseudo-label targets, and defect-paste augmentation |
| [`src/models/`](src/models/) | Model construction and internal input scaling |
| [`src/losses/`](src/losses/) and [`src/training/`](src/training/) | Supervised and soft-target losses, training loops, distributed execution, and averaged model weights |
| [`src/metrics/`](src/metrics/) | Mask evaluation, calibration, and expected-Dice decoding |
| [`src/distill.py`](src/distill.py) and [`src/predict.py`](src/predict.py) | Teacher-archive construction and checkpoint inference |
| [`configs/`](configs/) | Six selected Gen-3 training configurations |
| [`scripts/`](scripts/) | Final submission assembly, gain summaries, evidence verification, and figure generation |
| [`evidence/`](evidence/) and [`figures/`](figures/) | Recorded outcomes, provenance hashes, and exportable charts |
| [`tests/`](tests/) | Functional checks for data, masks, distillation, training behavior, and inference |

The release was checked with 60 passing tests, a bounded training run on real competition images, real-checkpoint inference, teacher export, and fresh-clone figure regeneration. The [verification record](docs/VERIFICATION.md) describes the executed paths and their limits.

## Scope and limitations

This is a competition research implementation. It has no independent private-test confirmation or production inspection validation. Local validation is limited by repeated defect patches, possible teacher exposure across folds, and single-seed training. The public result was selected through repeated leaderboard feedback.

The repository publishes selected Gen-3 code and configurations. Earlier training implementations, competition images, weights, and probability caches are excluded. Complete reproduction of the historical ensemble is not self-contained here; rebuilding the winning CSV requires the original probability maps. [NOTICE.md](NOTICE.md) records rights and dependency terms.

## Further reading

- [Technical report](docs/REPORT.md): data analysis, methods, experiments, distillation, and negative controls.
- [Largest gains and best strategy](docs/REPORT.md#11-which-steps-gave-the-largest-gains): ranked transitions and the reasoning behind the final approach.
- [Reproducibility guide](docs/REPRODUCIBILITY.md): environment, access requirements, commands, and artifact provenance.
- [Final ensemble recipe](docs/FINAL_RECIPE.md): exact probability blends, calibration constants, and the map manifest.
- [Development history](docs/HISTORY.md): preserved research provenance and release scope.
