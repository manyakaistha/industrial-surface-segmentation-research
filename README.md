# Industrial surface defect segmentation

This repository releases selected Python training, distillation, and inference code, with a report of the four-class industrial steel strip study (`800 x 128` grayscale images, `11,393` labeled training strips, `3,000` test inputs).

The best tested public leaderboard score is **`0.77353`** (submission `58757663`, CSV SHA256 `dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`). That submission combines a 22-map pre-Gen-3 ensemble (`0.76402`, submission `58614423`) with 10 Gen-3 checkpoints spanning four architecture families (`ConvNeXtV2-Base + UPerNet`, `CAFormer-M36 + UPerNet`, `MiT-B5 + SegFormer/UPerNet`, and `HRNet-W48 + FPN`). The score is `+0.11328` above the earliest submission-ID-backed baseline (`0.66025`, submission `57388202`) and `+0.00951` above the best tested pre-Gen-3 calibration (`0.76402`). Public scores evaluate an undisclosed public subset of the `3,000` test inputs using an unpublished official scorer.

## Key empirical findings

1. **Two-domain training split caused validation drift.** Source classification (archived `reports/source_membership.csv`, excluded from public release; aggregate summary in [domain_and_dataset_summary.csv](evidence/domain_and_dataset_summary.csv)) splits the `11,393` training strips into `7,360` verified 2x-downscaled Severstal strips (`64.6%`), `3,967` non-Severstal composite strips labeled `other` (`34.8%`), and `66` ambiguous strips (`0.6%`). The `3,000` test inputs contain `0` verified Severstal matches, `2,977` `other`-classified strips (`99.23%`), and `23` ambiguous strips (`0.77%`). Evaluating local changes on held-out `other` strips aligned local selection with public outcomes.
2. **2x internal input scaling recovered small defects.** Upsampling inputs to `256 x 1600` inside the model wrapper while keeping native `128 x 800` logits and labels raised standalone held-out `other` pair-proxy scores by `+0.0124` to `+0.0371` across three tested architectures (all 90% paired image-bootstrap intervals above zero) and lifted the public score from `0.72457` to `0.73763` (`+0.01306`).
3. **Expected-Dice decoding and pixel calibration transferred to public scores.** Replacing fixed softmax thresholds with expected-Dice top-k pixel decoding (`D1k`), Bayes presence pruning with foreground-union rescue (`FGRU`), class-specific de-exclusivization, Platt logit calibration on `defect_c` and `defect_d`, and topological hole filling lifted public performance from `0.74591` to `0.76402` (`+0.01811` cumulative across decoding and calibration steps).
4. **Hard pseudo-labeling saturated early, and a matched-parent control exposed a calibration confound.** Gen-1 hard pseudo-label replacements added `+0.00138` (`0.75641` to `0.75779`), but Gen-2 hard pseudo-labeling produced `4` negative and `2` positive raw standalone point estimates across the `6` audited folds (none with a 90% CI above zero; no broad incremental gain established) and added only `+0.00007` publicly (`0.76095` to `0.76102`). In the pooled MiT-B4 audit (`n = 2,362` disjoint `other` images), applying the fixed `1.45` power calibration to plain parents gave a similar gain (`+0.00285`) to `Gen-2^1.45` (`+0.00274`), establishing no incremental student gain (`-0.00011`, 90% CI `[-0.00129, +0.00127]`).
5. **Gen-3 joint changes lifted both single-model and ensemble ceilings.** Introducing calibrated soft-target distillation from the `0.76402` teacher, cross-domain test-background RectPaste, EMA weight selection, Hybrid Dice, and four orthogonal architectures jointly raised the standalone single-checkpoint public score from `0.73307` (`sf2x_f0`, submission `58603608`) to `0.76178` (`gen3_convnextv2b_uper_f0`, submission `58672265`, `+0.02871`) and raised the best tested ensemble score to `0.77353`. Because Gen-3 changed these components together, individual causal shares are not isolated. The selected cross-generation recipe (`68p/88m`) scored `+0.00313` above the tested pure Gen-3 recipe (`0.77040`, submission `58736320`), where presence share, mask share, and family weights varied jointly.

## Public score progression

![Submission-ID-backed public score progression from 0.66025 to 0.77353](figures/fig01_public_score_progression.png)

*Figure 1: Chronological progression of 80 archived, non-probe, submission-ID-backed public scores. Three earlier prose-only baselines without stored submission IDs (`0.59839`, `0.61957`, `0.64526`) are recorded as `INCONCLUSIVE` in [public_score_progression.csv](evidence/public_score_progression.csv) and excluded from the verified envelope. Official scorer formulas and public subset size are unpublished; local validation proxies are excluded from this axis.*

| Milestone | Submission ID | Public score | Delta vs prior best | Evidence status | Primary change |
| :--- | :---: | :---: | :---: | :--- | :--- |
| ResNet34 sigmoid baseline | None | `0.59839` | n/a | `INCONCLUSIVE_prose_only` | Initial native baseline (prose only, no receipt) |
| EfficientNet-B2 5-way softmax | `57388202` | `0.66025` | Baseline | `archived_submission_id_and_ledger` | Disjoint 5-way softmax head recovers `defect_b` |
| 5-fold B2 + 5-fold EfficientNetV2-S | `57960243` | `0.69841` | `+0.03816` | `archived_submission_id_and_ledger` | 12-model two-family CNN ensemble |
| Native SegFormer MiT-B2 + WPFormer | `58144636` | `0.72457` | `+0.02616` | `archived_submission_id_and_ledger` | 16-model 1x transformer and wavelet blend |
| 3-family 2x input scale (3 folds) | `58330940` | `0.74591` | `+0.02134` | `archived_submission_id_and_ledger` | `256 x 1600` internal scale with native labels |
| Expected-Dice top-k decoding (`D1k`) | `58333138` | `0.75398` | `+0.00807` | `archived_submission_id_and_ledger` | Top-k pixel selection inside fixed presence |
| 5-fold R3 + Haar replacement | `58415654` | `0.75641` | `+0.00243` | `archived_submission_id_and_ledger` | 5-fold 2x blend (`0.15` base / `0.85` 2x) |
| Gen-1 5-student + Bayes decoder | `58450948` | `0.76095` | `+0.00454` | `archived_submission_id_and_ledger` | Hard pseudo-label replacements + eDice + FGRU |
| Gen-2 raw SF fold-1 replacement | `58454742` | `0.76102` | `+0.00007` | `verified_api_score_receipt` | Only Gen-2 student with positive public transfer |
| Platt logit (`c`, `d`) + hole fill | `58614423` | `0.76402` | `+0.00300` | `verified_api_score_receipt` | Calibrated pixel probabilities, locked presence |
| Gen-3 Wave-1 4-arch split blend | `58678604` | `0.77199` | `+0.00797` | `verified_upload_receipt_sha_and_ledger` | Joint Soft-KD + Test-BG RectPaste + 4 families |
| Gen-3 Wave-3 10-model (`68p/88m`) | `58757663` | **`0.77353`** | `+0.00154` | `verified_upload_receipt_sha_and_ledger` | Best tested cross-generation recipe |

## Distillation findings and Gen-3 recipe comparison

![Gen-2 matched-parent negative control and three-generation distillation outcomes](figures/fig03_distillation_negative_and_positive.png)

*Figure 3: Gen-2 matched-parent control on held-out `other` folds (left) and public leaderboard outcomes across distillation rounds (right).*

![All 10 Gen-3 checkpoints and tested Wave-3 recipes](figures/fig05_gen3_models_and_blend_peak.png)

*Figure 5: Independent verification of all 10 Gen-3 checkpoints on held-out `other` folds (left) and categorical comparison of six tested Wave-3 10-model recipes (right).*

## Best tested inference pipeline

```mermaid
flowchart LR
    I["Input strip (128x800, 4-flip TTA)"] --> B["Pre-Gen-3 base (22 maps, 0.76402)"]
    I --> G["Gen-3 10 models (2x internal scale)"]
    G --> C["5f ConvNeXtV2-Base UPerNet"]
    G --> A["2f CAFormer-M36 UPerNet"]
    G --> M["2f MiT-B5 (SegFormer/UPerNet)"]
    G --> H["1f HRNet-W48 FPN"]
    B --> P["Presence blend: 32% base + 68% 4-arch"]
    C --> P
    A --> P
    M --> P
    H --> P
    B --> K["Mask blend: 12% base + 88% top-3 (48/32/20)"]
    C --> K
    A --> K
    M --> K
    P --> D["Presence gate: softmax + min-area + eDice + FGRU"]
    K --> Q["De-exclusivized q_c -> Power (a,b) / Platt (c,d) -> Top-k + hole fill"]
    D --> O["Submission CSV (12,000 rows, 0.77353)"]
    Q --> O
```

## Quickstart and reproduction limits

Reproducing all PNG and SVG figures from the released scrubbed CSV tables requires only Python and `uv`, with no private data or model weights:

```bash
uv sync
uv run python scripts/make_figures.py
```

The supplied training configurations were used with two CUDA GPUs and pretrained backbones. They require a local soft-target teacher archive; the first training run can download backbone weights. Adjust batch size for other hardware. Checkpoint inference supports CPU, CUDA, and MPS.

Running training, soft-target teacher export, or single-image inference requires authorized competition data under `data/public/` and a local checkpoint or teacher archive (`data/teacher_gen3_soft.npz`):

```bash
# Train a Gen-3 model from one of the six released configs under configs/
uv run python -m src.train --config configs/convnextv2_base_upernet_w2.json

# Build a quantized soft-target teacher archive from exported probability tensors
uv run python -m src.distill --probs map1.npy map2.npy --image-ids ids.json --output data/teacher_gen3_soft.npz

# Run single-image inference with 4-flip TTA and default thresholds/areas
uv run python -m src.predict --checkpoint best_model.pt --image sample.jpg --hvflip \
    --thresholds 0.2 0.2 0.35 0.35 --min-area 50 100 100 200 --output prediction.json
```

Reproducing the `0.77353` submission CSV from scratch is not complete in this public release: pre-Gen-3 legacy training pipelines (Phases 1 to 4), raw competition images and masks (`data/public/`), trained checkpoints, and exported float16 test probability maps are excluded due to competition data terms, scope, and artifact size constraints. The six configs under `configs/` cover only the Gen-3 architecture families and do not reconstruct the pre-Gen-3 ensemble. When archived pre-Gen-3 and Gen-3 test probability maps are recovered locally, the standalone builder `scripts/build_final_submission.py` reproduces the exact decoupled `68p/88m` arithmetic and `CFG_PLATT_FILL` decoder from a portable map manifest. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for pinned dependencies, released configs, data and weight access limits, original evidence SHA256 hashes, and verification steps.

## Documentation and evidence map

- Full technical report: [docs/REPORT.md](docs/REPORT.md)
- Reproducibility, access limits, and verification commands: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- Figure captions and source mapping: [figures/FIGURE_CAPTIONS.md](figures/FIGURE_CAPTIONS.md)
- Scrubbed evidence tables and original SHA256 manifest: [evidence/evidence_manifest.json](evidence/evidence_manifest.json)
- Functional checks: [docs/VERIFICATION.md](docs/VERIFICATION.md)
- Final map manifest and decoder: [docs/FINAL_RECIPE.md](docs/FINAL_RECIPE.md)
- Rights, attribution, and redistribution terms: [NOTICE.md](NOTICE.md)
