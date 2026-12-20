# Industrial surface defect segmentation

Python training, knowledge distillation, and inference for four-class steel-strip segmentation. The study uses 800 × 128 images and examines how input resolution, model diversity, mask decoding, and teacher targets affect segmentation quality.

The best recorded public score is **0.77353**, produced by a cross-generation ensemble with separate blends for defect presence and mask shape. The [research report](docs/REPORT.md) explains the method, experimental progression, negative findings, and evidence limits.

## What improved the result most?

The largest adjacent increase in the recorded ensemble results came from **adding SegFormer to the CNN ensemble**. The strongest later sequence combined **2× input models, ensemble expansion, and expected-Dice mask decoding**.

| Change | Public score before | Public score after | Observed increase |
| --- | ---: | ---: | ---: |
| Add SegFormer to the CNN ensemble | 0.69841 | 0.72042 | **+0.02201** |
| Expand EfficientNet-B2 to five folds | 0.66025 | 0.67803 | +0.01778 |
| Add EfficientNetV2-S fold 0 | 0.67985 | 0.69297 | +0.01312 |
| Introduce the two-family 2× input blend | 0.72457 | 0.73763 | +0.01306 |
| Use expected-Dice mask decoding | 0.74591 | 0.75398 | +0.00807 |

![Largest recorded gains and selected research phases](figures/fig06_strategy_gains.png)

The ranking covers 76 archived ensemble submissions, with one submitted artifact at each comparison endpoint. Scores come from the competition's undisclosed public subset of 3,000 test inputs. They reflect repeated recipe selection, without seed replication or isolated causal attribution. [Submission pairs, derivation, and limitations](docs/REPORT.md#11-which-steps-gave-the-largest-gains) accompany the [source table](evidence/strategy_gains.csv).

## Best tested strategy

The final approach combined test-like validation, finer input detail, complementary encoders, and calibrated mask decoding. Its Gen-3 models used soft-target distillation, test-background RectPaste, EMA, and Hybrid Dice together. Their individual effects were not isolated.

| Decision | Selected recipe |
| --- | --- |
| Validation | Use held-out `other` strips for model selection; account for patch reuse and teacher-exposure limits |
| Image geometry | Enlarge inputs internally by 2×; return logits to the native 128 × 800 grid |
| Gen-3 families | ConvNeXtV2-Base UPerNet, CAFormer-M36 UPerNet, MiT-B5 SegFormer/UPerNet, and HRNet-W48 FPN |
| Presence probabilities | 32% earlier ensemble + 68% Gen-3 |
| Mask probabilities | 12% earlier ensemble + 88% Gen-3 |
| Mask decoding | Expected-Dice top-k, class-specific calibration, and interior hole filling |

The selected submission, `58757663`, scored **0.77353**. It retained the earlier ensemble alongside ten Gen-3 checkpoints. This is the best tested competition recipe, with no independent private-test confirmation. [Strategy conclusions](docs/REPORT.md#12-what-was-the-best-strategy) and [exact inference weights](docs/FINAL_RECIPE.md) describe how it was selected.

Hard pseudo-label distillation had limited returns in Gen-2. The report includes the matched-parent calibration control that prevented an apparent calibration gain from being attributed to new student weights.

## Use the repository

Install the pinned environment, verify the evidence tables, and regenerate the figures:

```bash
uv sync --locked
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/make_figures.py
```

These commands require no competition data or model weights. Training and checkpoint inference require authorized data and external artifacts. The released training configurations target two CUDA GPUs; inference also supports CPU and MPS. See the [reproducibility guide](docs/REPRODUCIBILITY.md) for data access, teacher construction, training, and prediction commands.

The repository includes selected Gen-3 Python modules and six configurations. Earlier training implementations, competition images, weights, and probability caches are excluded. Rebuilding the winning CSV requires the original probability maps; complete reproduction of the historical ensemble is not self-contained here.

## Repository guide

| Path | Contents |
| --- | --- |
| `src/` | Data loading, models, losses, distillation, training, calibration, and inference |
| `configs/` | Selected Gen-3 training recipes |
| `scripts/` | Final submission assembly, gain summaries, evidence verification, and figures |
| `evidence/` | Result tables and provenance hashes |
| `figures/` | Exportable PNG and SVG charts |
| `tests/` | Functional checks for the released implementation |

Read the [full report](docs/REPORT.md), [reproduction instructions](docs/REPRODUCIBILITY.md), [release verification](docs/VERIFICATION.md), and [development history](docs/HISTORY.md). [NOTICE.md](NOTICE.md) records rights and dependency terms.
