# Release verification

The release was checked in a separate Python 3.10 environment created with `uv sync`. Dependencies are pinned in `pyproject.toml` and resolved in `uv.lock`.

## Executed paths

- `uv run --locked pytest -q`: 60 tests passed. The suite covers native-size masks, RLE round trips, teacher archive construction, pseudo-label mixing, soft-target losses, EMA selection, RectPaste, and subprocess inference. The final-map CLI test verifies an exact rectangular mask and rejects a wrong input digest before creating output.
- `uv run --locked python -m src.train`: one epoch on four real fold-0 training images and four validation images, using `resnet18`, `Unet`, no pretrained weights, CPU, batch size 2, and disabled experiment uploads. Training wrote `best.pt`, calibration, and evaluation artifacts outside the repository. The calibration SHA256 matched the written checkpoint.
- `uv run --locked python -m src.predict`: loaded that newly written checkpoint and its calibration to predict a real competition strip. All four RLE masks were bounded and matched their recorded pixel counts.
- The same inference CLI loaded the archived `gen3_convnextv2b_uper_f0` ConvNeXtV2-Base UPerNet checkpoint with four-flip TTA on competition test image `0ATN06ZB48`. The output masks passed the same bounds and count checks. This was a functional inference check on one image with unavailable test labels.
- `uv run --locked python -m src.distill`: exported three recorded teacher images to a quantized soft-target archive. The output shape was `3 x 4 x 128 x 800`, and every pixel's foreground-channel sum was at most 255.
- `scripts/build_final_submission.py`: decoded three recorded teacher images reused in every map slot into twelve template-aligned rows. It rejected a wrong map digest before creating output. This exercises the manifest and CSV boundary; the reused maps are not the winning ensemble inputs.
- The ported final decoder matched the recorded original decoder on eight full-size probability cases, including all-zero maps.
- A read-only decode-and-score pass over all ten archived Gen-3 validation arrays matched the released evidence rows. It used each model's canonical held-out `other` IDs and ground-truth RLE masks, one checkpoint per model/fold, and the stored Platt decoder. The Fold-1 three-family blend also matched its recorded result. The private verification script and logs are retained outside Git because their input paths are local.
- The archived winning CSV was checked against its recorded SHA256, all 12,000 template identifiers, and every RLE mask's canonical form and bounds.

The bounded training check is not a model-quality experiment. Its predictions and validation values are excluded from the research results. Checkpoints, images, maps, and raw verification logs remain outside public Git.

At the initial release, the public clone was installed with `uv sync --locked`. Its command entrypoints and seven evidence digests passed. Two successive exports produced byte-identical copies of all ten PNG/SVG files after removing SVG timestamps and fixing the element-ID salt.

## Re-run public checks

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/make_figures.py
```

Training and checkpoint inference checks require the external inputs described in [the reproducibility guide](REPRODUCIBILITY.md). The exact final-map contract is in [the final recipe](FINAL_RECIPE.md).

## Strategy summary verification

`scripts/summarize_gains.py` reproduces 37 positive best-score transitions and four phase comparisons from 76 eligible ensemble records. Every reported delta was checked against its two endpoint scores, and the transitions were checked for descending gain order. The largest transition ends at submission `57970678`. The eight released evidence tables pass their manifest hashes. Two successive exports of all twelve PNG/SVG figures are byte-identical. These commands summarize archived outcomes; they do not rerun competition scoring.

## Evidence limits

The recorded public score was not recomputed against organizer labels. Complete regeneration of the winning CSV from its original ensemble maps has not been demonstrated for this release. The report distinguishes archived submission records, local validation results, and functional release checks.
