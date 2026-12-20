# Final ensemble recipe

The final recorded public result is 0.77353 for submission 58757663. Its CSV SHA256 is `dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`.
This is one selected competition submission on the public test partition. It is not a repeated-run estimate or an unseen private-test result.

## Probability construction

`scripts/build_final_submission.py` retains the float32 accumulation order and mask decoder from the recorded final builder. It accepts probability maps rather than downloading models or submitting predictions.

The legacy probability pool is `0.15 * old_base + 0.85 * new_dep`. The new dependency pool gives each of five SegFormer maps weight 0.08, each of four B4 maps weight 0.10, each of two additional B4 maps weight 0.05, and each of five WPFormer maps weight 0.02. These are the historical names in the manifest. Some maps are already mixtures or distilled students; the ten Gen-3 additions are not the full model count.

The Gen-3 family maps are:

| Family | Map names | Fold averaging |
| --- | --- | --- |
| ConvNeXtV2-Base UPerNet | cnx0 through cnx4 | 0.20 per fold |
| CAFormer-M36 UPerNet | caf0, caf1 | 0.45, 0.55 |
| MiT-B5 SegFormer/UPerNet | b5_0, b5_1 | 0.45, 0.55 |
| HRNet-W48 FPN | hr0 | One fold |

Presence uses 32% legacy pool and 68% Gen-3. Within Gen-3, family weights are 37.5% ConvNeXtV2, 27.5% CAFormer, 25% MiT-B5, and 10% HRNet. Mask shape uses 12% legacy pool and 88% Gen-3, with family weights 48%, 32%, and 20% for ConvNeXtV2, CAFormer, and MiT-B5.

Presence first applies softmax exclusivity, class thresholds `[0.2, 0.2, 0.35, 0.35]`, and component areas `[50, 100, 100, 200]`. Expected-Dice cutoffs are `[0.45, 0.48, 0.50, 0]`. Classes a and c can be restored by a connected foreground region of at least 220 and 160 pixels, respectively, with total foreground probability at least 0.55 and class probability at least 0.20.

For an active class, the decoder conditions its mask probability on competing foreground mass, then applies the stored class calibration. Classes a and b use power transforms. Classes c and d use Platt transforms and interior hole filling. Expected-Dice top-k selects mask pixels. Final class masks may overlap.

## Input contract

You need the original ordered probability maps. They are excluded from Git, along with datasets and model weights. A checkpoint alone does not provide the complete final ensemble.

A JSON manifest has a top-level ordered `image_ids` list and `maps` dictionary. Every map entry has `path`, `sha256`, and its own matching ordered `image_ids` list. Paths are relative to the manifest. Map arrays must be `.npy` files of shape `N x 4 x 128 x 800`, with float16 or float32 probabilities in class order a, b, c, d. SHA256 binds the supplied bytes, and the ID list declares the map order. The builder cannot independently prove that a caller assigned the correct IDs or checkpoint provenance.

```json
{
  "image_ids": ["example_image"],
  "maps": {
    "old_base": {
      "path": "maps/old_base.npy",
      "sha256": "<SHA256>",
      "image_ids": ["example_image"]
    }
  }
}
```

The abbreviated example shows one entry. Supply every name listed in `MAP_NAMES` in the builder. The CSV template must have exactly one row per image/class pair and columns `ID,image_id,defect_type,mask_rle`.

```bash
uv run python scripts/build_final_submission.py --manifest artifacts/maps.json --template data/public/sample_submission.csv --output outputs/submission.csv
```

The command verifies hashes, order, shape, and probability bounds before writing. It preserves template order and writes one space for empty masks. The output path must not exist.

## Verification limits

The release preparation compared the ported decoder with the original decoder on eight full-size cases, including all-zero maps. The CLI also decoded three recorded soft-teacher images into twelve rows and rejected a deliberately wrong map digest before creating output. The teacher image was reused in all map slots for that functional check. That check does not reproduce the competition score.

The recorded best CSV was independently checked against its SHA256 and all 12,000 template identifiers. A complete regeneration of that CSV from original ensemble maps has not been demonstrated for this release. Those maps are not distributed. The public score remains an archived result with the access and selection limits described in the report.
