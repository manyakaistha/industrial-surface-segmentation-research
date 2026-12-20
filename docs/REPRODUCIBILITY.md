# Reproducibility guide

This guide lists the released artifacts, excluded private assets, commands for deterministic figure regeneration, requirements for rebuilding the `0.77353` submission CSV, and verification limits.

## 1. Released versus excluded artifacts

### Released in this repository

- Report and guides: [README.md](../README.md), [docs/REPORT.md](REPORT.md), [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md), [figures/FIGURE_CAPTIONS.md](../figures/FIGURE_CAPTIONS.md).
- Scrubbed evidence tables:
  - [evidence/public_score_progression.csv](../evidence/public_score_progression.csv)
  - [evidence/domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv)
  - [evidence/resolution_1x_vs_2x.csv](../evidence/resolution_1x_vs_2x.csv)
  - [evidence/distillation_gen1_gen2.csv](../evidence/distillation_gen1_gen2.csv)
  - [evidence/decoding_and_calibration.csv](../evidence/decoding_and_calibration.csv)
  - [evidence/reliability_calibration_bins.csv](../evidence/reliability_calibration_bins.csv)
  - [evidence/gen3_models_and_blends.csv](../evidence/gen3_models_and_blends.csv)
  - [evidence/strategy_gains.csv](../evidence/strategy_gains.csv), derived public-score transitions and phase comparisons.
  - [evidence/evidence_manifest.json](../evidence/evidence_manifest.json) (maps released tables to `62` original archived evidence files and records their SHA256 digests).
- Reproducible figure generator and rendered assets: [scripts/make_figures.py](../scripts/make_figures.py) and `figures/fig01` through `fig06` in both PNG (`300` DPI) and SVG formats.
- Released CLI modules (`src.train`, `src.distill`, `src.predict`), canonical split and weight files (`reports/folds.csv`, `source_other_train`, `test_mix_weights`), and six Gen-3 training configs under `configs/`:
  - `configs/convnextv2_base_upernet_f0.json`
  - `configs/convnextv2_base_upernet_w2.json`
  - `configs/caformer_m36_upernet_w2.json`
  - `configs/mit_b5_segformer_f0.json`
  - `configs/mit_b5_upernet_w2.json`
  - `configs/hrnet_w48_fpn_f0.json`
- Standalone final-submission builder (added by the release integrator): `scripts/build_final_submission.py`, which takes a portable probability-map manifest and reproduces the exact decoupled `68p/88m` blend arithmetic and `CFG_PLATT_FILL` decoder without submission tooling.

### Excluded due to competition rules, privacy, or artifact size

- **Pre-Gen-3 legacy training implementations (Phases 1 to 4).** Legacy scripts and model wrappers for native CNNs, native transformers, wavelet/frequency pilots, and Gen-1/Gen-2 hard pseudo-label pipelines are omitted from this clean release. The six configs under `configs/` cover only the Gen-3 architecture families and do not reconstruct the full historical pre-Gen-3 ensemble.
- **Full per-image archival source-membership table (`reports/source_membership.csv`).** Excluded from public release because it contains per-image Severstal cross-match metadata; aggregate counts are published in [evidence/domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv), and its original SHA256 digest is recorded in [evidence/evidence_manifest.json](../evidence/evidence_manifest.json).
- **Competition images and ground-truth masks (`data/public/`).** Not redistributed. Obtain directly from the competition host under the original competition rules (`11,393` training JPEGs, `3,000` test JPEGs, `train.csv`, `sample_submission.csv`).
- **External Severstal reference images.** Used read-only during source-composition analysis and never included in training or redistributed here.
- **Trained model checkpoints (`*.pt`).** The full research workspace contains `353` gitignored checkpoints, including the `10` Gen-3 checkpoints (`3.45` GB total) and the `22` pre-Gen-3 ensemble checkpoints. None of those private weights are publicly hosted or redistributed in this release.
- **Exported probability maps (`*.npy`, `*.npz`) and soft-target teacher archive (`teacher_gen3_soft.npz`).** Private float16 4-flip validation and test probability maps are excluded due to size and upstream data derivation terms.
- **Account credentials, upload scripts, and operational logs.** All platform account identifiers, local machine paths, and automated submission scripts are stripped from this release.

Rights, attribution, and existing redistribution terms are documented in [NOTICE.md](../NOTICE.md). No new license is assigned to excluded data or third-party pretrained weights.

## 2. Environment setup and pinned versions

Manage Python dependencies with `uv` (`pyproject.toml` and `uv.lock`):

```bash
uv sync
```

Observed pinned library versions for reproduction: `torch 2.8`, `torchvision 0.23`, `segmentation-models-pytorch 0.5`, `timm 1.0.30`, `numpy 2.2.6`, `opencv-python-headless 5.0.0.93`, `matplotlib 3.10.9`, and `pandas 2.3.3`. Figure regeneration requires only standard library modules (`argparse`, `csv`, `pathlib`), `numpy`, and `matplotlib`.

## 3. CLI entrypoints and figure regeneration

### Reproducing all figures (runs offline without private assets)

Run the deterministic figure script from the repository root:

```bash
uv run python scripts/make_figures.py
```

Expected output: `12` files written under `figures/`:

- `figures/fig01_public_score_progression.{png,svg}`
- `figures/fig02_domain_shift_and_resolution_2x.{png,svg}`
- `figures/fig03_distillation_negative_and_positive.{png,svg}`
- `figures/fig04_decoding_and_reliability_calibration.{png,svg}`
- `figures/fig05_gen3_models_and_blend_peak.{png,svg}`
- `figures/fig06_strategy_gains.{png,svg}`

To rebuild the gain summary from the original released score ledger, run `uv run --locked python scripts/summarize_gains.py` before regenerating figures. It ranks the 37 positive best-score transitions among 76 ensemble records, excludes diagnostic probes and standalone trials, and records submission IDs for every endpoint.

The figure command reads exclusively from `evidence/*.csv`. It does not rerun model training, test inference, or leaderboard scoring.

### Training, soft-target distillation, and inference commands

These commands require authorized competition data under `data/public/` and, for distillation-based training configs, a soft-target teacher archive at `data/teacher_gen3_soft.npz`:

```bash
# Train using one of the six released Gen-3 configs
uv run python -m src.train --config configs/convnextv2_base_upernet_w2.json

# Build a quantized soft-target teacher archive from exported probability tensors
uv run python -m src.distill --probs map1.npy map2.npy --weights 0.5 0.5 \
    --image-ids ids.json --output data/teacher_gen3_soft.npz

# Run single-image prediction with 4-flip TTA and default thresholds/areas
uv run python -m src.predict --checkpoint best_model.pt --image sample.jpg --hvflip \
    --thresholds 0.2 0.2 0.35 0.35 --min-area 50 100 100 200 --output prediction.json
```

## 4. Reproducing the `0.77353` submission CSV

**Important scope limit:** From-scratch reproduction of the exact `0.77353` submission (`submission.csv`, SHA256 `dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`, submission `58757663`) is **not complete in this release**. Pre-Gen-3 legacy training implementations (Phases 1 to 4) are omitted, so the six released configs under `configs/` train Gen-3 models only and cannot by themselves reconstruct the 22-map pre-Gen-3 base (`0.76402`) or its calibrated teacher (`teacher_gen3_soft.npz`).

1. **If all `27` archived float16 test probability maps are recovered locally:** prepare a portable JSON manifest pointing to the `17` pre-Gen-3 map tensors (`old_base`, five `sf2x`/`sf2xpl`, six `b4aug2x`/`b4aug2xpl`, five `wp2x`) and `10` Gen-3 test probability maps (`cnx0` through `cnx4`, `caf0` and `caf1`, `b5_0` and `b5_1`, `hr0`), then run `scripts/build_final_submission.py` against `data/public/sample_submission.csv`.
2. **What the six released Gen-3 configs do support:** given authorized competition data under `data/public/`, the shipped `reports/folds.csv` and `source_other_train` / `test_mix_weights` metadata, and a locally provided soft-target teacher archive at `data/teacher_gen3_soft.npz`, `src.train`, `src.distill`, and `src.predict` support retraining individual Gen-3 architecture families, exporting soft-target teachers, and running 4-flip single-image inference. Retraining on different GPUs or cuDNN versions will not reproduce exact floating-point bitstreams or identical SHA256 digests.

## 5. Verification checks and provenance hashes

### Checks verifiable from this public release alone

1. Verify every released CSV table digest matches `released_tables` in [evidence/evidence_manifest.json](../evidence/evidence_manifest.json):

```bash
uv run --locked python scripts/verify_evidence.py
```

2. Re-run `uv run python scripts/make_figures.py` and confirm all `12` PNG/SVG files regenerate cleanly without errors.

### Checks verified in the read-only source workspace before release

- **Peak submission integrity:** Root `submission.csv` SHA256 (`dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`) matched `submission.metadata.json`, the archived candidate CSV under `runs/gen3_20261121/wave3_peak_submissions/candidates/gen3_w3_10m_68p88m/submission.csv`, and the upload receipt recording submission reference `58757663`, with `12,000` exact template rows and zero blank masks.
- **Gen-3 standalone validation verification:** All `10` Gen-3 held-out `other` scores (`0.73844` to `0.77422`) and the Fold-1 3-family standalone score (`0.78811`, `pos_dice = 0.74534`) were independently recomputed directly from the archived `val_other_hvflip.npz` arrays and canonical ground truth.
- **Original artifact hashes:** All `62` original evidence files (receipts, JSON evaluations, CSV ledgers, splits, and validation arrays) are hashed in `original_evidence_sources` inside [evidence/evidence_manifest.json](../evidence/evidence_manifest.json). Account identifiers in archived receipt filenames are redacted as `<redacted_account>` without altering the recorded file digests.

### Checks that cannot be re-executed publicly without unavailable inputs

- Re-scoring public leaderboard submissions against the competition server (scorer code and test ground-truth labels are unpublished).
- Re-running end-to-end inference over `data/public/test/` without recovering the private competition dataset and model checkpoints.
- Bit-exact verification of the three early prose-only baselines (`0.59839`, `0.61957`, `0.64526`), which lack stored submission IDs or API receipts and remain marked `INCONCLUSIVE`.
