# Industrial surface anomaly segmentation: empirical methods, negative controls, and cross-generation ensembling

## 1. Executive summary

This report documents an empirical segmentation study on four-class industrial steel strip anomalies (`800 x 128` grayscale strips, `11,393` labeled training images, `3,000` unlabeled test inputs). Across 80 archived, non-probe, submission-ID-backed public leaderboard evaluations, public scores rose from `0.66025` (EfficientNet-B2 5-way softmax, submission `57388202`) to **`0.77353`** (submission `58757663`, CSV SHA256 `dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`). Three earlier prose-only baselines (`0.59839`, `0.61957`, `0.64526`) lack stored submission IDs or receipts and are recorded as `INCONCLUSIVE` rather than connected to the verified trajectory.

The highest tested score (`0.77353`) was produced by a decoupled cross-generation ensemble (`gen3_w3_10m_68p88m`) combining a 22-map pre-Gen-3 ensemble (`0.76402`, submission `58614423`) with 10 Gen-3 models spanning four architecture families: five folds of `ConvNeXtV2-Base + UPerNet`, two folds of `CAFormer-M36 + UPerNet`, two folds of `MiT-B5` (`SegFormer` and `UPerNet`), and one fold of `HRNet-W48 + FPN`.

Five findings govern the study:

1. **Domain composition.** Archived source verification (`reports/source_membership.csv`, excluded from public release; aggregate counts released in [domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv)) showed that `64.6%` of the labeled training set (`7,360` of `11,393` strips) consists of verified 2x-downscaled Severstal strips, whereas the `3,000` test inputs contain `0` verified Severstal matches, `2,977` `other`-classified composite strips (`99.23%`), and `23` ambiguous strips (`0.77%`). Validating on the `3,967` confirmed `other` training strips rather than mixed-source folds was essential for reliable model selection.
2. **Input scale.** Upsampling inputs by 2x (`256 x 1600`) inside the model wrapper while preserving native `128 x 800` logits and masks improved standalone local held-out `other` scores by `+0.0124` to `+0.0371` across three tested architectures and lifted public score from `0.72457` to `0.73763` (`+0.01306`).
3. **Metric-aligned decoding and calibration.** Expected-Dice top-k pixel decoding (`D1k`), Bayes presence pruning with foreground-union rescue (`FGRU`), class-specific de-exclusivization, Platt logit scaling on `defect_c` and `defect_d`, and topological hole filling lifted public scores from `0.74591` to `0.76402` (`+0.01811` cumulative).
4. **Distillation limits and matched negative controls.** Hard-label pseudo-labeling gained `+0.00138` in Gen-1 (`0.75641` to `0.75779`) and saturated in Gen-2 (`+0.00007` publicly, `0.76095` to `0.76102`). In a pooled MiT-B4 audit (`n = 2,362` disjoint `other` images), applying the fixed `1.45` power calibration to plain parents produced a similar improvement (`+0.00285`) to calibrated Gen-2 students (`+0.00274`), establishing no incremental student gain (`-0.00011`, 90% CI `[-0.00129, +0.00127]`).
5. **Gen-3 joint bundle and non-isolation.** Replacing hard pseudo-labels and single-family `MiT` dominance with a joint Gen-3 training bundle (continuous soft-target distillation from the `0.76402` teacher, cross-domain test-background RectPaste, EMA weight selection, Hybrid Dice, and four architectures) raised single-checkpoint public score from `0.73307` (`58603608`) to `0.76178` (`58672265`, `+0.02871`) and ensemble peak score to `0.77353` (`+0.00951` above `0.76402`). Because those changes were introduced together, this study does not claim isolated causal gains for individual Gen-3 components.

### 1.1 Which steps gave the largest gains?

**The largest adjacent increase in the recorded ensemble results was adding SegFormer to the CNN ensemble: `+0.02201`.** The public score rose from `0.69841` (submission `57960243`) to `0.72042` (`57970678`). This transition added SegFormer folds 0 and 1 to the existing 12-model CNN ensemble. It supports adding a complementary model family to that recipe. It does not isolate self-attention, backbone capacity, or the effect of adding two checkpoints.

The ranking below uses the chronological best-score envelope of `76` archived ensemble submissions in [public_score_progression.csv](../evidence/public_score_progression.csv). It excludes the three prose-only baselines, two diagnostic probes, and four standalone single-model trials. Each row compares one newly recorded best with the preceding recorded best. `scripts/summarize_gains.py` computes all `37` positive transitions with decimal arithmetic and writes [strategy_gains.csv](../evidence/strategy_gains.csv).

| Rank | Recorded transition | Before | After | Increase | Submission pair |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Add SegFormer folds 0 and 1 to the CNN ensemble | 0.69841 | 0.72042 | **+0.02201** | 57960243 → 57970678 |
| 2 | Expand EfficientNet-B2 to five folds | 0.66025 | 0.67803 | +0.01778 | 57388202 → 57850274 |
| 3 | Add EfficientNetV2-S fold 0 to the seven-member blend | 0.67985 | 0.69297 | +0.01312 | 57908841 → 57941328 |
| 4 | Introduce the two-family 2x input blend | 0.72457 | 0.73763 | +0.01306 | 58144636 → 58284107 |
| 5 | Replace fixed mask decoding with expected-Dice top-k | 0.74591 | 0.75398 | +0.00807 | 58330940 → 58333138 |

These are archived scores on the same competition's undisclosed public test subset, selected through repeated public feedback. There is one submitted artifact at each endpoint, without seed replication or uncertainty intervals for the public differences. Submission IDs identify the archived runs; the source ledger records their original scripts and result files. The table ranks observed recipe transitions, not isolated causal effects.

![Largest recorded transitions and selected research phases](../figures/fig06_strategy_gains.png)

*Figure 6: The five largest adjacent best-score increases among 76 archived ensemble submissions (upper panel), and four selected research-phase comparisons (lower panel). The lower panel aggregates multiple changes. The panels overlap and must not be added together. Source: [strategy_gains.csv](../evidence/strategy_gains.csv), generated by `scripts/summarize_gains.py`; chart: `scripts/make_figures.py`.*

The strongest later sequence was **2x input models, ensemble expansion, and expected-Dice mask decoding**. Together they raised the public score from `0.72457` (`58144636`) to `0.75398` (`58333138`), an observed `+0.02941`. That sequence includes several changes and is not one ablation. Within it, the `+0.00807` decoding transition is particularly informative: the probability maps and presence decisions stayed fixed, so it directly tests mask selection rather than additional training.

The Gen-3 program then improved the calibrated pre-Gen-3 result from `0.76402` (`58614423`) to `0.77353` (`58757663`), an observed `+0.00951`. This is the total of joint training changes and subsequent ensemble selection, not the gain from soft distillation alone. For context, Gen-1 students plus the presence decoder gave `+0.00454` (`0.75641`, `58415654`, to `0.76095`, `58450948`), and the two mask-calibration steps gave `+0.00300` (`0.76102`, `58454742`, to `0.76402`, `58614423`). These phase comparisons have the same public-score selection and replication limits as the table.

### 1.2 What was the best strategy?

**The best tested strategy combined fine-detail segmentation, complementary model families, and separate decisions for presence and mask shape.** The selected artifact was the cross-generation `68p/88m` ensemble, not a single student model.

The evidence supports the following order of decisions:

1. **Select models on the relevant image source.** Held-out `other` strips more closely matched the test distribution than the mixed-source validation set. This changed how candidate models were judged; no isolated public-score gain is assigned to the diagnostic itself. Patch reuse and teacher exposure still limit the independence of local validation.
2. **Improve the probability maps before refining small thresholds.** The large 2x input gains supported preserving fine defect detail. Adding complementary encoder families gave larger recorded increases than many later operating-point changes.
3. **Use metric-aligned mask selection.** Expected-Dice top-k decoding made a substantial mask-only improvement. Class-specific probability calibration and hole filling then improved the same general decoding approach.
4. **Combine Gen-3 with the earlier ensemble.** Soft targets, test-background RectPaste, EMA, Hybrid Dice, and architecture diversity were introduced jointly. The best final recipe retained the earlier ensemble for both presence and mask prediction.
5. **Tune presence and shape separately.** The final recipe used `32%` earlier ensemble plus `68%` Gen-3 for presence, and `12%` earlier ensemble plus `88%` Gen-3 for mask probabilities. Gen-3 presence combined ConvNeXtV2, CAFormer, MiT-B5, and HRNet; mask prediction concentrated on the first three families. Section 7.2 and [the final recipe](FINAL_RECIPE.md) give the exact weights and decoder.

The main negative result is equally useful: repeating hard pseudo-label distillation did not establish a broad student gain. The raw Gen-2 fold-1 replacement improved the deployed public result by only `+0.00007` (`58450948` to `58454742`), while the matched-parent calibration comparison found no incremental B4 student benefit. Gen-3's larger improvement supports its combined recipe, but the study cannot identify which individual Gen-3 training component contributed most.

For a new dataset, this ordering is a research starting point. The exact ensemble weights and calibration constants were selected on this competition and need independent validation before transfer.

## 2. Problem, geometry, and evaluation metric

### 2.1 Image geometry and label structure

All `11,393` training images and `3,000` test images are `800 x 128` (`width = 800`, `height = 128`, aspect ratio `6.25:1`) grayscale JPEGs stored with identical RGB channels (`0` true-color images; verified in `reports/eda_stats.json` from `src/eda/eda_phase2.py`). Each image has four target channels (`defect_a`, `defect_b`, `defect_c`, `defect_d`), producing `45,572` training rows and `12,000` test submission rows.

Full-dataset exploratory auditing (`reports/eda_stats.json`) established five structural constraints:

- **Strict pixel disjointness.** Across all `1,198` multi-class training images (`1,072` with two classes, `126` with three classes, `0` with four classes), `0` pixels carry two or more defect labels. This makes a 5-way mutually exclusive softmax head (background plus four defect classes) exact for ground-truth pixel targets.
- **Severe class and empty-strip imbalance.** Clean strips account for `5,516` of `11,393` training images (`48.42%`). Positive image counts are `defect_a`: `1,081` (`9.49%`), `defect_b`: `313` (`2.75%`), `defect_c`: `4,100` (`36.00%`), and `defect_d`: `1,707` (`14.98%`). Foreground pixels cover only `3.09%` of the canvas (`a`: `0.069%`, `b`: `0.018%`, `c`: `1.953%`, `d`: `1.046%`).
- **Orientation and aspect-ratio sensitivity.** Square resizing degrades ground-truth mask geometry (mean IoU `0.784`, 5th percentile `0.494`), whereas native `128 x 800` processing preserves mask fidelity (IoU `1.0`). Defects exhibit strong directional morphology (`defect_b` vertical hairlines with median bbox `10 x 84` and elongation `8.1`; `defect_d` horizontal streaks with bimodal `0` and `180` degree orientation), ruling out free rotation augmentation.
- **Low-contrast texture defects.** Local foreground-versus-background intensity effect sizes (Cohen's d) are `+0.32` for `defect_a` and `+0.52` for `defect_b`, but only `+0.01` for `defect_c` and `+0.08` for `defect_d`. Classes `c` and `d` are primarily texture anomalies rather than intensity outliers.
- **Run-length encoding clamp quirk.** Two training rows (`0NP2L0WSNN/defect_c` and `NENLYN247T/defect_c`) have a final run ending at index `102,401` on a `102,400`-pixel canvas. Training decoders clamp `end = min(end, 102400)`, while submission validators enforce strict in-bounds encoding and single-ASCII-space (`" "`) sentinels for empty predictions.

### 2.2 Official metric and local validation proxy

The competition overview describes the official score as:

$$\text{Score} = 0.70 \times \text{ForegroundDice} + 0.20 \times \text{FalsePositiveScore} + 0.10 \times \text{EmptyAccuracy}$$

The exact averaging formula and the exact false-positive term are unpublished, and the public leaderboard evaluates an undisclosed public subset of the `3,000` test inputs. Local validation therefore uses an explicitly approximate pair-level proxy (`score_pair_proxy` in `src/metrics/segmentation.py` and `scripts/blend_search.py`):

$$\text{Proxy} = 0.70 \times \overline{\text{Dice}}_{\text{GT positive pairs}} + 0.30 \times \text{Accuracy}_{\text{GT empty pairs}}$$

To test whether the unpublished scorer behaves like a per-pair weighted combination of positive-pair Dice and empty-pair accuracy, an intentional diagnostic probe (`runs/metric_probe_20261114/p1_tiny_blob_on_empty.csv`, submission `58332954`) added a 4-pixel foreground square to every predicted-empty pair (`9,089` pairs) in the `0.74591` submission (`58330940`). Public score dropped from `0.74591` to `0.46583` (`-0.28008`). Under a `0.30` empty-pair weight, a drop of `0.28008` corresponds to an implied test empty-pair accuracy near `0.934` (`0.28008 / 0.30`) and mean positive-pair Dice near `0.666`. A separate diagnostic probe blanked all `defect_b` predictions from the `0.72042` submission (`58048747`), dropping public score by `-0.01332` (`0.70710`), which ruled out unweighted class-macro averaging (where blanking a full class would drop `0.25` of foreground weight).

Despite that structural agreement, the local `0.70 / 0.30` proxy is distinct from the unpublished official scorer. Throughout this report, local validation proxy values and public leaderboard scores are reported separately and never plotted on a shared axis.

## 3. Two-domain dataset structure and validation protocol

### 3.1 Severstal versus `other` domain split

Cross-matching all `14,393` competition images against the public Severstal Steel Defect Detection training set (comparison only, never used as extra training data; archived scripts `scripts/severstal_check/{match,verify,source}.py`, outputs `runs/op_probe_20261109/{match,verify,source}.json`, and excluded archival table `reports/source_membership.csv`, summarized in released [domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv)) revealed a sharp domain split summarized in Table 1 and Figure 2A.

| Split | Domain subset | Images | Share of split | Clean rate | `defect_a` | `defect_b` | `defect_c` | `defect_d` | Spectral centroid | HF power | Mean JPEG bytes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Train | Severstal-matched | `7,360` | `64.60%` | `55.65%` | `6.01%` | `1.62%` | `34.27%` | `5.33%` | `0.03192` | `0.02203` | `22,401` |
| Train | `other`-confirmed | `3,967` | `34.82%` | `34.86%` | `15.83%` | `4.79%` | `39.37%` | `33.00%` | `0.04749` | `0.04049` | `30,552` |
| Train | Ambiguous | `66` | `0.58%` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Test | Severstal-matched | `0` | `0.00%` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Test | `other`-confirmed | `2,977` | `99.23%` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Test | Ambiguous | `23` | `0.77%` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Test | All test inputs | `3,000` | `100.00%` | n/a | `22.03%*` | `6.60%*` | `47.93%*` | `32.97%*` | `0.04790` | `0.04014` | `29,883` |

*Source: [domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv), aggregated from excluded archival `reports/source_membership.csv` and `runs/op_probe_20261109/source.json` (hashes in [evidence_manifest.json](../evidence/evidence_manifest.json)). Asterisked test class rates are predicted positive rates of the `0.77353` submission over all `3,000` test inputs, not ground-truth labels.*

The `7,360` Severstal-matched training strips are verified 2x area-downscaled copies of Severstal training images (high-pass correlation median `0.80` versus random-pair maximum `0.040`; mask Dice `0.952` across a `500`-image sample in `runs/op_probe_20261109/verify.json`). The `3,967` `other`-confirmed training strips closely match the `3,000` test inputs in spectral centroid (`0.04749` vs `0.04790`), high-frequency power (`0.04049` vs `0.04014`), and JPEG size (`30.6` KB vs `29.9` KB). Because `23` test strips (`0.77%`) remain classified as ambiguous, test is accurately described as `0%` Severstal-matched and `99.23%` confirmed `other`, not `100%` confirmed `other`.

![Two-domain prevalence shift and 2x input scale gain by domain](../figures/fig02_domain_shift_and_resolution_2x.png)

*Figure 2: Two-domain image prevalence shift between Severstal-matched and `other`-confirmed strips (Panel A) and standalone 2x minus 1x local held-out pair-proxy deltas with 90% paired image-bootstrap intervals (Panel B). Source tables: [domain_and_dataset_summary.csv](../evidence/domain_and_dataset_summary.csv), [resolution_1x_vs_2x.csv](../evidence/resolution_1x_vs_2x.csv).*

### 3.2 Composite structure and mild cross-fold leakage

A template-matching and seam-continuity probe (`scripts/jigsaw_probe.py`, `runs/jigsaw_probe/`, over all `3,967` train-`other` and `3,000` test strips) tested whether `other` strips tile larger images or share overlapping crops:

- **No strip tiling or shared backgrounds.** Vertical seam recovery on a half-strip positive control achieved `95%` top-1 accuracy, whereas real strips matched the random null (`0.10%` below ratio `0.5` versus `50.6%` for tiled halves). Shifted window matching found zero whole-strip overlaps.
- **Within-split defect patch reuse.** The `other` domain consists of copy-paste composites: `1` to `3` single-class ground-truth components (mask plus a `4` to `7` pixel halo, random horizontal/vertical flips, brightness anchored to the target steel background) pasted onto clean steel strips (`scripts/paste_generator_stats.py`, `runs/paste_stats_20261114/`).
- **Zero detected train-to-test patch reuse.** Under the `z >= 10` template rule (`100%` label agreement on `103` train-to-train hits across `64` strips), `0` train-to-test hits occurred against `~78` expected under split-invariant reuse. Label carry-over from train into test offered zero score gain.
- **Mild cross-fold leakage caveat.** Among confident train-to-train patch copies (`143` to `161` train-`other` strips, `3.6%` to `4.1%`), `76%` to `81%` of copied pairs fall into different folds of `reports/folds.csv`. Local held-out `other` validation scores are therefore slightly optimistic for models that memorize training defect instances.

### 3.3 Canonical splits and statistical protocol

All fold-based experiments use the canonical combination-stratified 5-fold split in `reports/folds.csv` (seed `42`, `15` label-combination strata). Confirmed `other` strip counts per fold are: Fold 0 (`n = 791`), Fold 1 (`n = 814`), Fold 2 (`n = 807`), Fold 3 (`n = 775`), and Fold 4 (`n = 780`), totaling `3,967` strips. Local model comparisons use paired image-level bootstrap resampling (`1,000` or `2,000` resamples, nominal 90% confidence intervals) over held-out `other` strips. Uncertainty intervals reflect finite-sample strip variance for a single training seed per fold, not multi-seed variance.

## 4. Real score progression across five modeling regimes

Figure 1 plots all `80` archived, non-probe, submission-ID-backed public leaderboard evaluations from [public_score_progression.csv](../evidence/public_score_progression.csv). Early prose-only baselines (`ResNet34 sigmoid 0.59839`, `Retuned 4-flip 0.61957`, `EfficientNet-B1 sigmoid 0.64526`, and approximate `ConvNeXtV2 Nano ~0.63`) have no stored submission ID or API receipt and are therefore labeled `INCONCLUSIVE` and excluded from the verified envelope.

![Submission-ID-backed public score progression](../figures/fig01_public_score_progression.png)

*Figure 1: Chronological progression of 80 archived, non-probe, submission-ID-backed public scores from `0.66025` (`57388202`) to `0.77353` (`58757663`). Three earlier prose-only rows without stored submission IDs and two diagnostic probes are excluded from the curve. Source: [public_score_progression.csv](../evidence/public_score_progression.csv).*

### 4.1 Phase 1: Native CNNs and 5-way softmax (`0.66025` to `0.69841`)

Checkpoint diagnosis of the earlier sigmoid EfficientNet-B1 model (`scripts/review_b1_runs.py`, `reports/b1_run_review/`) showed that `defect_b` reached `0.483545` independent positive Dice on the `61` held-out Fold-0 `defect_b` images at threshold `0.5`, but exclusive argmax post-processing collapsed `defect_b` positive Dice to `0.0` due to uncalibrated channel competition. Switching to a 5-way softmax head with `EfficientNet-B2 + U-Net++ + scSE` (`configs/efficientnet_b2_softmax_ddp.json`) recovered `defect_b` (Fold-0 4-flip positive Dice `0.44538`) and achieved `0.66025` (submission `57388202`).

Scaling `EfficientNet-B2` to 5 folds (`57850274`) reached `0.67803` (`+0.01778`). Blending natural-sampling and positive-crop warm starts (`57908841`, 7 members) nudged the score to `0.67985` (`+0.00182`). Adding a second CNN encoder family, `EfficientNetV2-S + U-Net + scSE`, across folds 0 to 4 (`57941328` -> `57952800` -> `57960243`, 12 members) raised the public score to `0.69841` (`+0.01856`). A binary `defect_b` specialist (`references/specialists.md`) degraded proxy scores (`-0.00929` and `-0.00400`) and was rejected.

### 4.2 Phase 2: Native transformers, frequency pilots, and rejected native-scale ideas (`0.72042` to `0.72457`)

Introducing global self-attention via native-resolution `SegFormer MiT-B2` (folds 0 and 1 added to the 12-model CNN base, submission `57970678`) produced the largest single architecture jump of the native-resolution era: `0.69841` to `0.72042` (`+0.02201`). Adding shift-augmented `MiT-B4` across folds 0 and 1 (`58056231` -> `58116545`) reached `0.72298`, corrected full-data B2/B4 fits (`58129028`) reached `0.72343`, `FreqFusion` (`58138351`) reached `0.72386`, and two-fold native `WPFormer (pvt_v2_b2)` (`58144636`, 16-model ensemble) reached `0.72457`.

Native-scale experimentation also yielded a large set of cleanly rejected hypotheses documented in `track_record/strategies/STRATEGY_LEDGER.csv`:

- **Broadening or pruning the same native pool failed:** a 21-model blend (`58046932`, `0.71956`) and a selective 4-model blend (`58048213`, `0.71670`) both trailed `0.72042`.
- **Native-scale training tweaks failed frozen `+0.005` fold-0 gates:** differential AdamW (`+0.00133`, CI `[-0.00038, +0.00313]`), Lovasz-softmax (`-0.00052` standalone vs control), encoder-transfer U-Net (`-0.00135`), native mixed-width crops (`+0.00435`), and 1x `CAFormer-S18` (`58118477`, `0.72139`).
- **Heuristic post-processing and meta-stacking hurt publicly:** Gaussian smoothing sigma `0.45` (`58049631`, `0.71761`), a residual CNN stacker (`58057176`, `0.70944`; 50% blend `58057181`, `0.71916`), single-fold `other`-tuned operating points (`58149975`, `0.72246`), and presence gates (`58260487`, `0.72383`, despite `+0.0087` on Fold 1 `other`) all degraded public scores.
- **Steel-only normalization and naive copy-paste failed locally:** steel-only z-score normalization (`runs/res_round_20261112/eval_wpnorm_f0/eval.json`) dropped Fold-0 `other` by `-0.0088` (90% CI `[-0.0163, -0.0004]`). Poisson copy-paste with top-k presence loss (`runs/source_ft_20261109/bundle_eval/eval.json`) dropped the Fold-0 `other` blend by `-0.0037` (90% CI `[-0.0071, -0.0003]`).

### 4.3 Phase 3: 2x internal input resolution and frequency reversal (`0.73763` to `0.75641`)

Error analysis showed that missed small `defect_a`, `defect_b`, and `defect_c` instances on `other` strips dominated the remaining gap at native `128 x 800` resolution. Wrapping models with bilinear 2x input enlargement (`256 x 1600`) and returning logits to native `128 x 800` before loss and evaluation (`NativeResolutionModel` in `src/models/segmentation.py`; targets never resampled) produced large, consistent gains across every tested family (Table 2 and Figure 2B).

| Model | Fold | Subset | 1x standalone | 2x standalone | Standalone delta | 90% paired CI | Miss rate `a` (1x -> 2x) | Miss rate `b` (1x -> 2x) | Source file |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| WPFormer `pvt_v2_b2` | 0 | `other` | `0.70433` | `0.71671` | `+0.01238` | `[+0.00370, +0.02287]` | `37.4% -> 30.9%` | `44.7% -> 26.3%` | `runs/res_round_20261112/eval_wp2x_f0/eval.json` |
| WPFormer `pvt_v2_b2` | 0 | `severstal` | `0.79046` | `0.79538` | `+0.00491` | `[-0.00179, +0.01182]` | `9.9% -> 7.7%` | `13.0% -> 13.0%` | `runs/res_round_20261112/eval_wp2x_f0/eval.json` |
| WPFormer `pvt_v2_b2` | 1 | `other` | `0.70269` | `0.72960` | `+0.02691` | `[+0.01705, +0.03555]` | `30.8% -> 22.5%` | `40.0% -> 42.5%` | `runs/res_round2_20261112/eval_wp2x_f1/eval.json` |
| WPFormer `pvt_v2_b2` | 1 | `severstal` | `0.78517` | `0.78523` | `+0.00007` | `[-0.00534, +0.00583]` | `8.5% -> 9.6%` | `4.5% -> 4.5%` | `runs/res_round2_20261112/eval_wp2x_f1/eval.json` |
| SegFormer `mit_b2` | 0 | `other` | `0.70898` | `0.73750` | `+0.02852` | `[+0.01946, +0.03796]` | `40.7% -> 34.1%` | `36.8% -> 21.1%` | `runs/res_round2_20261112/eval_sf2x_f0/eval.json` |
| SegFormer `mit_b2` | 0 | `severstal` | `0.78939` | `0.80207` | `+0.01269` | `[+0.00753, +0.01851]` | `9.9% -> 9.9%` | `13.0% -> 4.3%` | `runs/res_round2_20261112/eval_sf2x_f0/eval.json` |
| B4aug `mit_b4` | 0 | `other` | `0.70108` | `0.73817` | `+0.03709` | `[+0.02745, +0.04842]` | `33.3% -> 22.0%` | `26.3% -> 21.1%` | `runs/res_round3_20261112/eval_b4aug2x_f0/eval.json` |
| B4aug `mit_b4` | 0 | `severstal` | `0.76826` | `0.78242` | `+0.01416` | `[+0.00808, +0.02107]` | `7.7% -> 8.8%` | `0.0% -> 0.0%` | `runs/res_round3_20261112/eval_b4aug2x_f0/eval.json` |

*Source: [resolution_1x_vs_2x.csv](../evidence/resolution_1x_vs_2x.csv). Single-seed evaluations; 90% paired image-bootstrap CIs. Note that Severstal-subset gains are also positive with CIs excluding zero for SegFormer `mit_b2` (`+0.01269`) and B4aug `mit_b4` (`+0.01416`).*

On the public leaderboard, blending the 2x models with the frozen `0.72457` 1x base drove rapid gains: two-family 2x (`58284107`) reached `0.73763` (`+0.01306`), three-family 2x (`58287032`) reached `0.74166`, and three-fold 2x (`58330940`) reached `0.74591`. After switching to `D1k` expected-Dice top-k decoding (`58333138`, `0.75398`, Section 6), expanding to 4 folds (`58334790`, `0.75491`) and 5 folds (`58360308`, `0.75491`) showed fold saturation within the same three families; shifting blend mass toward `MiT-B4` (`R3`: `0.15` 1x base + `0.85` 2x mix at `0.4 / 0.5 / 0.1` for `SF / B4 / WP`, submission `58362849`) reached `0.75604`.

**Frequency-domain negative transfer.** A Fold-0 2x pilot (`scripts/frequency_eval.py`, `runs/frequency_next_20261115/evaluation.json`, `n = 791` `other` strips) tested Fourier spectral-band augmentation and a Haar wavelet adapter (`WaveletSegformer`) replacing one `MiT-B4` member. Locally, Fourier replacement improved the Fold-0 blend by `+0.00213` (90% CI `[+0.00057, +0.00389]`) and beat two B4-reduction controls, whereas Haar was inconclusive (`+0.00080`, CI `[-0.00044, +0.00192]`). Publicly, the ranking reversed (`58415625` to `58415667`): full Fourier replacement dropped to `0.75510` (`-0.00094` vs `0.75604`), half Fourier reached `0.75618`, split Fourier/Haar reached `0.75608`, and Haar replacement reached `0.75641` (`+0.00037`). Single-fold local gains around `+0.002` did not reliably transfer to public scores.

## 5. Knowledge distillation across three generations (including negative findings)

Distillation was tested across three distinct generations with sharply different outcomes (Figure 3).

![Gen-2 matched-parent negative control and three-generation distillation public outcomes](../figures/fig03_distillation_negative_and_positive.png)

*Figure 3: Gen-2 hard-label student audit and matched calibrated-parent control on held-out `other` folds (Panel A) alongside public leaderboard outcomes across Gen-1, Gen-2, and Gen-3 distillation rounds (Panel B). Panel A uses local Bayes proxy deltas; Panel B uses live public scores on a separate axis. Source tables: [distillation_gen1_gen2.csv](../evidence/distillation_gen1_gen2.csv), [public_score_progression.csv](../evidence/public_score_progression.csv).*

### 5.1 Gen-1 hard pseudo-labeling (`0.75641` to `0.75779`)

Gen-1 trained 2x `SegFormer MiT-B2` and `MiT-B4` students on labeled training strips mixed with hard argmax test pseudo-labels generated from the `R3` teacher (low-confidence pixels below `0.70` masked as `IGNORE = -1`).

- Adding a single student (`sf2xpl_f0`) at `20%` weight (`r3_pl20`, submission `58365406`) degraded public score from `0.75604` to `0.75500` (`-0.00104`).
- Replacing two plain fold members (`b4aug2x_f1`, `sf2x_f2`) with matched students (`pl_rep_f1f2`, `58440136`) improved public score from `0.75641` to `0.75681` (`+0.00040`), outperforming 50/50 parent-student averaging (`pl_ms_f1f2`, `58440139`, `0.75659`).
- Replacing four plain members across folds 0 to 2 (`pl_rep_f0f1f2`, `58447489`) reached `0.75779` (`+0.00138` over `0.75641`). A fifth fold-1 student with power calibration (`pl_rep_5st_cal`, `58450944`) reached `0.75850`, and pairing the five Gen-1 students with the Bayes decoder (`pl_rep_5st_bayes`, `58450948`) reached `0.76095`.

### 5.2 Gen-2 hard pseudo-labeling audit: negative findings and matched-parent control

Gen-2 trained six additional hard pseudo-label students (`sf2x_f{1,3,4}` and `b4aug2x_f{2,3,4}`) under `runs/gen2_distill_20261117/`. Before any test export, a strict checkpoint- and ID-bound FP32 evaluation audit (`scripts/gen2_export.py`, `scripts/gen2_audit.py`, `runs/gen2_completion_20261117/evaluation.json` and `pooled_b4.json`) evaluated all six students standalone against their plain parents on canonical held-out `other` folds (`2,000` paired image bootstraps). A legacy bug where fold 2+ validation lookups aliased fold 1 was caught and fixed before running this audit. Table 3 reports the exact Bayes-decoder audit results.

| Member | Fold (`n` strips) | Comparison | Baseline | Candidate | Delta | 90% paired CI | Pos Dice (base -> cand) | Empty acc (base -> cand) | Outcome |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sf2x_f1` | Fold 1 (`814`) | Raw Gen-2 vs plain parent | `0.75185` | `0.75268` | `+0.00084` | `[-0.00142, +0.00333]` | `0.68204 -> 0.68718` | `0.91473 -> 0.90552` | Public `+0.00007` (`58454742`) |
| `sf2x_f3` | Fold 3 (`775`) | Raw Gen-2 vs plain parent | `0.73470` | `0.73256` | `-0.00214` | `[-0.00501, +0.00104]` | `0.66655 -> 0.67090` | `0.89372 -> 0.87642` | Rejected, no test export |
| `sf2x_f4` | Fold 4 (`780`) | Raw Gen-2 vs plain parent | `0.74234` | `0.74027` | `-0.00207` | `[-0.00637, +0.00245]` | `0.67089 -> 0.67853` | `0.90905 -> 0.88433` | Rejected, no test export |
| `b4aug2x_f2` | Fold 2 (`807`) | Raw Gen-2 vs plain parent | `0.72692` | `0.72562` | `-0.00130` | `[-0.00316, +0.00103]` | `0.66977 -> 0.67148` | `0.86026 -> 0.85193` | Rejected |
| `b4aug2x_f3` | Fold 3 (`775`) | Raw Gen-2 vs plain parent | `0.72554` | `0.72399` | `-0.00155` | `[-0.00476, +0.00162]` | `0.67064 -> 0.67004` | `0.85365 -> 0.84985` | Rejected |
| `b4aug2x_f4` | Fold 4 (`780`) | Raw Gen-2 vs plain parent | `0.73982` | `0.74033` | `+0.00052` | `[-0.00179, +0.00325]` | `0.68345 -> 0.68760` | `0.87133 -> 0.86337` | Rejected |
| **Pooled B4** | Folds 2 to 4 (`2,362`) | Raw Gen-2 vs plain parent | `0.73080` | `0.73001` | `-0.00079` | `[-0.00220, +0.00071]` | `0.67645` (cand) | `0.85500` (cand) | Negative point estimate |
| **Pooled B4** | Folds 2 to 4 (`2,362`) | `Gen-2^1.45` vs plain parent | `0.73080` | `0.73354` | `+0.00274` | `[+0.00059, +0.00488]` | `0.66600` (cand) | `0.89115` (cand) | Confounded by `1.45` power |
| **Pooled B4** | Folds 2 to 4 (`2,362`) | `Plain^1.45` vs plain parent | `0.73080` | `0.73365` | `+0.00285` | `[+0.00063, +0.00498]` | `0.66385` (cand) | `0.89651` (cand) | Matched calibration control |
| **Pooled B4** | Folds 2 to 4 (`2,362`) | **`Gen-2^1.45` vs `Plain^1.45`** | `0.73365` | `0.73354` | **`-0.00011`** | **`[-0.00129, +0.00127]`** | `0.66385 -> 0.66600` | `0.89651 -> 0.89115` | **No net student gain** |

*Source: [distillation_gen1_gen2.csv](../evidence/distillation_gen1_gen2.csv), from `runs/gen2_completion_20261117/{evaluation.json,pooled_b4.json}`. Under `D1k` decoding, pooled `Gen-2^1.45` vs `Plain^1.45` was similarly null (`+0.00002`, 90% CI `[-0.00123, +0.00141]`).*

Three negative findings emerged from Gen-2:

1. **Consistent empty-accuracy tax.** On all six folds, raw Gen-2 hard-label students raised or held positive-pair Dice but reduced empty-pair accuracy by `0.38` to `2.47` percentage points, yielding `4` negative and `2` positive raw standalone point estimates (`sf2x_f1` `+0.00084` and `b4aug2x_f4` `+0.00052`, neither with a 90% CI excluding zero; no broad incremental gain established). Hard argmax targets combined with `pos_weight = 20` are a possible mechanism for elevated false-positive confidence on clean strips, though not isolated by a single-factor ablation.
2. **Matched calibration control refuted an apparent student win.** In the `n = 2,362` pooled MiT-B4 comparison, evaluating `Gen-2^1.45` against uncalibrated parents yielded `+0.00274` (90% CI `[+0.00059, +0.00488]`, `P > 0 = 0.9815`). However, applying the exact same fixed `1.45` exponent to the plain parents yielded a similar improvement (`+0.00285`, 90% CI `[+0.00063, +0.00498]`). Direct comparison (`Gen-2^1.45` versus `Plain^1.45`) established no incremental student gain (`-0.00011` Bayes, `+0.00002` D1k). B4 student test exports were closed without spending inference or submission slots.
3. **Minimal public lift and failed calibration transfer.** Four live public submissions with raw Kaggle API score receipts (`runs/gen2_completion_20261117/public/*.json`) tested Gen-2 in the full `0.76095` blend: raw `gen2_sf1` scored `0.76102` (`58454742`, `+0.00007`), calibrated `gen2_sf1^1.45` dropped to `0.76082` (`58454828`), isolated half-strength `gen2_sf1_half` scored `0.76100` (`58464828`, despite `+0.00205` local standalone Bayes gain in `half_evaluation_snapshot.json`), and `gen2_sf1_half_b4_parentcal` dropped to `0.76053` (`58463484`). Gen-2 checkpoint metadata also referenced a stale teacher tag and could not cryptographically bind historical teacher provenance; cross-fold teacher exposure also made local student validation potentially optimistic.

### 5.3 Gen-3 joint soft-target distillation, test-background RectPaste, and architecture expansion

Gen-3 replaced hard argmax pseudo-labels and single-family `MiT` dominance with a jointly changed training pipeline (`scripts/make_gen3_soft_teacher.py`, `scripts/gen3_round.py`, `runs/gen3_20261121/`):

1. **Continuous quantized soft targets (`pseudo_soft = True`).** Built `teacher_gen3_soft.npz` (`20.49` MiB, SHA256 `a93c133fb3bbba4818a3592623b35a85cd1869d1555e98ebe1aa888580ddc254`) from the `0.76402` (`rel_cal_platt_fill`, submission `58614423`) ensemble over all `3,000` test inputs, storing continuous `uint8` 4-channel probabilities (`sum <= 255`) rather than hard argmax masks with ignore zones, trained with mild class weights (`[3.0, 4.0, 1.5, 1.5]` in Wave 1; prior-balanced `[2.0, 2.5, 1.25, 1.25]` in Waves 2 and 3; `pseudo_fraction = 0.25`, `pseudo_weight = 0.75`).
2. **Cross-domain test-background RectPaste (`rect_paste_on_pseudo`).** Pasted fold-train-only `other`-domain ground-truth defect components (matching the measured composite generator in Section 3.2) onto unlabeled test strips (`0.45` probability in Wave 1 with uniform class power `0.0`; `0.25` probability in Waves 2 and 3 with class power `0.35`), providing noise-free ground-truth masks directly on test steel textures without leaking validation donors.
3. **Training regularization and objective.** Added rank-0 EMA weight tracking (`ema_decay = 0.998`, validating raw and EMA weights each epoch and selecting the stronger checkpoint), Hybrid Dice (`0.5` positive-pair Dice plus `0.5` class-balanced Dice), and differential encoder learning rates (`encoder_lr_scale` `0.35` to `0.50`, `zero_decay_norm_bias = True`).
4. **Four-family 2x architecture diversity.** Trained four distinct encoder-decoder families at 2x input scale: `ConvNeXtV2-Base (FCMAE IN22k) + UPerNet` (`97.8M` params), `CAFormer-M36 (SAIL IN22k) + UPerNet` (`61.1M`), `MiT-B5 + SegFormer/UPerNet` (`82.0M` / `89.8M`), and `HRNet-W48 + FPN` (`69.2M`).

**Causal attribution boundary.** Because all four changes were introduced simultaneously in Gen-3, single-factor ablations were not run. The combined Gen-3 bundle raised standalone single-checkpoint public score from `0.73307` (`sf2x_f0`, `58603608`) to `0.76178` (`gen3_convnextv2b_uper_f0`, `58672265`, `+0.02871`) and raised the best tested ensemble public score by `+0.00951` (`0.76402` to `0.77353`), but no individual causal share is claimed for Soft-KD, RectPaste, EMA, Hybrid Dice, or backbone capacity alone.

## 6. Decoding, pixel reliability calibration, and rejected post-processing

### 6.1 Expected-Dice top-k decoding and Bayes presence gating

A controlled decoding study (`scripts/decode_study.py`, `runs/decode_study_20261114/results.json`) on held-out `other` Fold 0 (`n = 791`) and Fold 1 (`n = 814`) established why threshold tuning had failed earlier and why expected-Dice top-k selection succeeded:

- **Fixed per-class thresholds were inert under softmax exclusivity.** Allowing per-class thresholds inside softmax argmax (`D3`, `D4_area`) changed local score by `<= 0.00005` on both folds.
- **Expected-Dice top-k selection (`D1k`) yielded large, clean gains.** Given calibrated pixel probabilities $p_1 \ge p_2 \ge \dots \ge p_M$ for a class already declared present, selecting the prefix length $k^*$ that maximizes expected Dice $\mathbb{E}[\text{Dice}(k)] \approx \frac{2 \sum_{i=1}^k p_i}{k + \sum_{i=1}^M p_i}$ improved Fold 0 `other` from `0.75659` to `0.76587` (`+0.00927`, 90% CI `[+0.00643, +0.01232]`) and Fold 1 `other` from `0.75682` to `0.76442` (`+0.00760`, 90% CI `[+0.00460, +0.01055]`), while keeping empty-pair accuracy unchanged (`0.92890` and `0.92514`). Publicly, `D1k` transferred almost one-for-one: `0.74591` (`58330940`) to `0.75398` (`58333138`, `+0.00807`).
- **Oracle bounds.** Perfect presence decisions with fixed masks (`O1`) reached `0.79130` (Fold 0) and `0.79254` (Fold 1); adding oracle per-pair thresholds (`O2`) reached `0.83644` and `0.83419`.
- **Bayes presence pruning, FGRU, and de-exclusivization.** Adding an expected-Dice presence floor (`ED_MIN = [0.45, 0.48, 0.50, 0.0]`), foreground-union rescue (`FGRU`: reinstating `defect_a` or `defect_c` when total foreground `>= 0.55`, class probability `>= 0.20`, and largest 8-connected component `>= 220` or `160` px), and de-exclusivized pixel probability $q_c = \text{clip}(p_c / (1 - \beta \cdot \text{clip}(\sum_{j \neq c} p_j, 0, 0.99)), 0, 1)$ lifted public score from `0.75779` to `0.76095` (`58450948`, `+0.00316`).

### 6.2 Pixel reliability calibration and topological hole filling (`0.76102` to `0.76402`)

Binning de-exclusivized pixel probabilities $q_c$ against empirical ground-truth pixel frequency across all `1,605` held-out `other` strips in folds 0 and 1 (`runs/v2_candidates_20261117/local_gains_f01.json`, [reliability_calibration_bins.csv](../evidence/reliability_calibration_bins.csv)) revealed systematic overconfidence across all four classes (Figure 4A). In the `[0.85, 0.95]` bin (`mean q_c` `0.903` to `0.908`), true positive pixel rates were only `0.638` (`a`), `0.544` (`b`), `0.675` (`c`), and `0.642` (`d`).

Because top-k expected-Dice decoding uses $q_c$ directly to compute optimal mask size $k^*$, overconfident probabilities inflate predicted mask area. Locking presence decisions identically (`0` presence flips across all `12,000` test rows) and calibrating only mask probabilities yielded two verified public improvements with raw Kaggle API score receipts:

1. **Class-specific power scaling (`rel_cal_76102`, submission `58468073`):** `0.76102` to `0.76250` (`+0.00148`).
2. **Platt logit scaling on `c`, `d` plus 4-connected interior hole filling (`rel_cal_platt_fill`, submission `58614423`):** replacing power scaling on `defect_c` (`beta = 0.30`, `a = 0.75`, `b = -0.60`, `fill_holes`) and `defect_d` (`beta = 0.45`, `a = 0.55`, `b = -0.85`, `fill_holes`) while retaining power scaling on `defect_a` (`beta = 0.60`, `gamma = 0.92`) and `defect_b` (`beta = 0.75`, `gamma = 0.88`) lifted public score to `0.76402` (`+0.00152`; Fold 0+1 CV delta `+0.00163`, 90% CI `[+0.00100, +0.00232]`, `local_cal_cv_f01.json`).

![Pixel reliability diagram and public impact of decoding and post-processing steps](../figures/fig04_decoding_and_reliability_calibration.png)

*Figure 4: Empirical pixel reliability of de-exclusivized ensemble probabilities across 1,605 held-out `other` strips (Panel A) and public score deltas for positive and negative decoding and post-processing interventions (Panel B). Source tables: [reliability_calibration_bins.csv](../evidence/reliability_calibration_bins.csv), [decoding_and_calibration.csv](../evidence/decoding_and_calibration.csv).*

### 6.3 Rejected post-processing and zero-training explorations

Multiple plausible post-processing interventions failed local cross-validation or failed to transfer publicly (Figure 4B and `references/platt_calibration.md`):

- **Hybrid calibration saturation (`58635916`):** `rel_cal_platt_hybrid` scored `0.76399` (`-0.00003` vs `0.76402`), failing to improve the tested pre-Gen-3 recipe.
- **Tighter presence gates (`58632584`):** raising `ED_MIN` to `[0.46, 0.48, 0.52, 0.0]` pruned `17` borderline pairs and improved local CV by `+0.00024`, but dropped public score to `0.76352` (`-0.00050`).
- **Local CV failures:** 2D morphological closing (`-0.00002` to `-0.00009`), 1D horizontal closing (`+0.00000` at 1x3/1x5, negative wider), test-time bilateral/guided filtering (`-0.00661`, injecting steel grain texture into masks), hard dark-pixel masking at intensity `< 15` (`-0.01319`, cutting dark defect cores located in active steel), and clone co-segmentation across `423` test pairs (`0` rescues; `97%` already agreed with mean local Dice `0.898`).
- **Gen-3 `seed65` connected-component pruning (`58757114`, `58757120`):** keeping only 8-connected D1k components whose peak raw probability reached `>= 0.65` (always preserving the strongest component) improved all `5/5` local `other` folds (`+0.00178` on multi-arch F0+F1, `+0.00106` 5-fold mean across `n = 3,967` strips via `scripts/gen3_postproc_lab.py` and `scripts/gen3_postproc_verify.py`). On the public leaderboard, however, `gen3_w3_10m_75p90m_seed65` (`212` RLEs altered, `0` presence flips) dropped from `0.77303` to `0.77202` (`-0.00101`), and stacking it with a Gen-3 calibration refit dropped further to `0.77188` (`-0.00115`). Because test ground-truth labels are unknown, pruning valid secondary test defect components is a possible explanation for this local-to-public reversal.

## 7. Gen-3 multi-architecture verification and best tested recipe (`0.77353`)

### 7.1 Independent verification of all 10 Gen-3 checkpoints

All 10 completed Gen-3 models were independently re-evaluated on canonical held-out `other` folds directly from their archived 4-flip validation arrays (`val_other_hvflip.npz`) using the frozen `CFG_PLATT_FILL` decoder (Table 4 and Figure 5A).

| Wave | Model | Architecture | Params (M) | Fold (`n`) | Best / total epoch | EMA selected | Local proxy (`0.70/0.30`) | Local pos Dice | Local empty acc | Public standalone |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 1 | `gen3_convnextv2b_uper_f0` | `ConvNeXtV2-Base + UPerNet` | `97.8` | F0 (`791`) | `16 / 16` | No | `0.76689` | `0.72098` | `0.87401` | `0.76178` (`58672265`) |
| Wave 1 | `gen3_caformerm36_uper_f0` | `CAFormer-M36 + UPerNet` | `61.1` | F0 (`791`) | `18 / 18` | No | `0.75948` | `0.72144` | `0.84823` | n/a |
| Wave 1 | `gen3_mitb5_sf_f0` | `MiT-B5 + SegFormer` | `82.0` | F0 (`791`) | `15 / 16` | No | `0.75248` | `0.71411` | `0.84200` | n/a |
| Wave 1 | `gen3_hrnetw48_fpn_f0` | `HRNet-W48 + FPN` | `69.2` | F0 (`791`) | `14 / 18` | Yes | `0.73844` | `0.68836` | `0.85530` | n/a |
| Wave 2 | `gen3_convnextv2b_uper_f1` | `ConvNeXtV2-Base + UPerNet` | `97.8` | F1 (`814`) | `16 / 18` | No | `0.77422` | `0.73133` | `0.87430` | n/a |
| Wave 2 | `gen3_mitb5_uper_f1` | `MiT-B5 + UPerNet` | `89.8` | F1 (`814`) | `16 / 16` | Yes | `0.76178` | `0.73020` | `0.83547` | n/a |
| Wave 2 | `gen3_convnextv2b_uper_f2` | `ConvNeXtV2-Base + UPerNet` | `97.8` | F2 (`807`) | `16 / 18` | Yes | `0.76389` | `0.71834` | `0.87019` | n/a |
| Wave 2 | `gen3_convnextv2b_uper_f3` | `ConvNeXtV2-Base + UPerNet` | `97.8` | F3 (`775`) | `17 / 18` | No | `0.76855` | `0.72738` | `0.86461` | n/a |
| Wave 3 | `gen3_convnextv2b_uper_f4` | `ConvNeXtV2-Base + UPerNet` | `97.8` | F4 (`780`) | `17 / 18` | No | `0.76758` | `0.72527` | `0.86630` | n/a |
| Wave 3 | `gen3_caformerm36_uper_f1` | `CAFormer-M36 + UPerNet` | `61.1` | F1 (`814`) | `14 / 15` | No | `0.76635` | `0.73141` | `0.84788` | n/a |

*Source: [gen3_models_and_blends.csv](../evidence/gen3_models_and_blends.csv), verified directly from archived `val_other_hvflip.npz` arrays against canonical ground truth. Single seed per fold. Note that student models were trained with soft targets from the all-fold `0.76402` teacher, so local held-out scores reflect potential cross-fold teacher exposure.*

Key validation observations from Table 4 and `runs/gen3_20261121/wave1/eval_summary.json`:

- Across all 5 folds, `ConvNeXtV2-Base + UPerNet` achieved a standalone mean local proxy of `0.76823` (range `0.76389` to `0.77422`).
- `CAFormer-M36 + UPerNet` achieved the highest single-model local positive-pair Dice (`0.72144` on Fold 0; `0.73141` on Fold 1) and the largest single-model Fold-0 blend gain when added at `25%` weight to the pre-Gen-3 base (`+0.00595`, 90% CI `[+0.00198, +0.01017]`, `P > 0 = 0.9935`), ahead of `ConvNeXtV2-Base` (`+0.00529`, `P > 0 = 0.9815`), `MiT-B5` (`+0.00325`, `P > 0 = 0.9005`), and `HRNet-W48` (`+0.00035`, `P > 0 = 0.5635`).
- On Fold 1 (`n = 814`), combining the three Gen-3 `UPerNet` families (`45%` ConvNeXtV2-B + `30%` CAFormer-M36 + `25%` MiT-B5) without any pre-Gen-3 models reached `0.78811` local proxy (`pos_dice = 0.74534`, `empty_acc = 0.88791`).

### 7.2 Cross-generation decoupled ensembling and tested Wave-3 recipes

Wave 1 demonstrated two structural principles on the public leaderboard (`runs/gen3_20261121/wave1_submissions/` and `wave1_full_submissions/`):

1. Locking presence to `0.76402` (`0` presence flips) and blending `50%` Wave-1 Gen-3 masks (`gen3_w1_locked_mask50`, submission `58668019`) lifted public score from `0.76402` to `0.76830` (`+0.00428`), showing substantial pixel-localization gain independent of presence changes.
2. Decoupling the presence probability map (retaining conservative 4-architecture and pre-Gen-3 diversity) from the mask probability map (concentrating weight on the strongest `UPerNet` / `SegFormer` localizers) outperformed tied blends: `gen3_w1_split_4arch_top3` (`58678604`, `0.77199`) beat `gen3_w1_55b45_top3` (`58678601`, `0.77086`) by `+0.00113`.

In Wave 2, non-linear power-mean and pre-blend gamma presence combinations (`58706388` at `0.77212`, `58706393` at `0.77183`) and tightened expected-Dice gates (`58704359` at `0.77187`) reduced test positive prediction rates and trailed linear probability averaging (`58704349` at `0.77237`, `58706718` at `0.77257`).

Table 5 and Figure 5B summarize all six tested Wave-3 10-model recipes (`scripts/build_and_submit_gen3_w3.py` and `scripts/build_and_submit_gen3_w3_peak.py`).

| Recipe tag | Submission ID | Presence blend (base / Gen-3) | Mask blend (base / Gen-3) | Top-3 mask split (CNX / CAF / B5) | Test pred-rate sum | Public score | Delta vs `0.76402` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gen3_w3_10m_68p88m`** | **`58757663`** | **`32% / 68%`** | **`12% / 88%`** | **`48 / 32 / 20`** | **`1.0953`** | **`0.77353`** | **`+0.00951`** |
| `gen3_w3_10m_72p95m` | `58757677` | `28% / 72%` | `5% / 95%` | `50 / 32 / 18` | `1.1003` | `0.77322` | `+0.00920` |
| `gen3_w3_10m_75p90m` | `58736287` | `25% / 75%` | `10% / 90%` | `48 / 32 / 20` | `1.1037` | `0.77303` | `+0.00901` |
| `gen3_w3_10m_62p85m` | `58757835` | `38% / 62%` | `15% / 85%` | `48 / 32 / 20` | `1.0837` | `0.77267` | `+0.00865` |
| `gen3_w3_10m_85p95m` | `58736315` | `15% / 85%` | `5% / 95%` | `48 / 32 / 20` | `1.1207` | `0.77258` | `+0.00856` |
| `gen3_w3_10m_100g3` | `58736320` | `0% / 100%` | `0% / 100%` | `48 / 32 / 20` | `1.1743` | `0.77040` | `+0.00638` |

*Source: [gen3_models_and_blends.csv](../evidence/gen3_models_and_blends.csv) and `scripts/build_and_submit_gen3_w3{,_peak}.py`. All six recipes use the frozen `CFG_PLATT_FILL` decoder and `ED_OLD` presence thresholds. Note that presence share, mask share, and internal family weights varied jointly across recipes.*

![All 10 Gen-3 checkpoints and tested Wave-3 recipes](../figures/fig05_gen3_models_and_blend_peak.png)

*Figure 5: Independent held-out `other` verification of all 10 Gen-3 checkpoints (Panel A) and categorical public score comparison across all six tested Wave-3 10-model recipes (Panel B). Source: [gen3_models_and_blends.csv](../evidence/gen3_models_and_blends.csv).*

**Exact arithmetic of the best tested recipe (`gen3_w3_10m_68p88m`, `0.77353`).** Let $p_{\text{dep}}$ denote the pre-Gen-3 22-map ensemble probability tensor (`0.15` 16-model 1x base + `0.85` 5-fold 2x blend with five Gen-1/Gen-2 students). For the 10 Gen-3 models:

$$p_{\text{CNX}} = 0.20 \sum_{f=0}^{4} p_{\text{CNX},f}, \quad p_{\text{CAF}} = 0.45\,p_{\text{CAF},0} + 0.55\,p_{\text{CAF},1}, \quad p_{\text{B5}} = 0.45\,p_{\text{B5-SF},0} + 0.55\,p_{\text{B5-UPer},1}, \quad p_{\text{HR}} = p_{\text{HR},0}$$

$$p_{4\text{-arch}} = 0.375\,p_{\text{CNX}} + 0.275\,p_{\text{CAF}} + 0.250\,p_{\text{B5}} + 0.100\,p_{\text{HR}}$$

$$p_{\text{top3}} = 0.48\,p_{\text{CNX}} + 0.32\,p_{\text{CAF}} + 0.20\,p_{\text{B5}}$$

$$p_{\text{pres}} = 0.32\,p_{\text{dep}} + 0.68\,p_{4\text{-arch}}, \qquad p_{\text{mask}} = 0.12\,p_{\text{dep}} + 0.88\,p_{\text{top3}}$$

Binary masks are decoded from $(p_{\text{pres}}, p_{\text{mask}})$ via `decode_platt_candidate(..., CFG_PLATT_FILL)` with fixed `ED_MIN = (0.45, 0.48, 0.50, 0.0)`, `RU_MIN = (220, inf, 160, inf)`, class-specific de-exclusivization `beta = (0.60, 0.75, 0.30, 0.45)`, power calibration `gamma = (0.92, 0.88)` on `a, b`, Platt logit scaling `(0.75, -0.60)` and `(0.55, -0.85)` with 4-connected interior hole filling on `c, d`, and expected-Dice top-k pixel selection. The selected cross-generation recipe (`0.77353`) scored `+0.00313` above the tested pure Gen-3 recipe (`0.77040`, `58736320`); presence share, mask share, and family weights varied jointly between those recipes.

## 8. Limitations, evidence boundaries, and redistribution constraints

The public leaderboard repeatedly informed recipe selection. The reported maximum is selected on that same feedback set. Small recipe differences have no independent test confirmation, and no multi-seed uncertainty estimate is available.

1. **Unpublished official scorer and unknown public subset size.** Public leaderboard scores reflect an undisclosed public subset of the `3,000` test inputs evaluated under unpublished code. Private-leaderboard generalization cannot be measured without organizer scoring.
2. **Receipt granularity across phases.** Every score in Table 1 and Figure 1 has a stored submission reference ID except three early prose-only baselines (`0.59839`, `0.61957`, `0.64526`, marked `INCONCLUSIVE`). Raw Kaggle API `publicScore` JSON objects are archived on disk for Gen-2, V2, and Platt submissions (`58454742` through `58632584`). For Gen-3 submissions including `58757663` (`0.77353`), archived `public/*.json` files record upload confirmation (`status: SUBMITTED`, submission ref, and exact CSV SHA256), while the returned public score is recorded in `submission.metadata.json` and `track_record/scores/SCORE_HISTORY.csv`. Independent verification confirmed byte-exact SHA256 identity (`dc64999bf843432f14d185d18a7d24da03d54888563a17eb3f3c1ad1b884f93f`), `12,000` template-aligned rows, and zero blank masks on the archived root `submission.csv`.
3. **Single-seed folds and cross-fold exposure.** Each fold checkpoint was trained once with a single random seed. Paired bootstrap intervals capture image sampling variance, not training-seed variance. In addition, within-split copy-paste reuse (`3.6%` to `4.1%` confident copies, `76%` to `81%` cross-fold) and all-fold teacher exposure in Gen-1, Gen-2, and Gen-3 students can make local held-out `other` scores optimistic relative to unseen test strips.
4. **Unisolated Gen-3 component gains.** Gen-3 introduced Soft-KD, Test-BG RectPaste, EMA, Hybrid Dice, and four new architectures together. No claim of isolated component gain is supported.
5. **Unmet target.** The exploratory project goal of `0.80` was not reached; the remaining gap from the best tested public score (`0.77353`) is `0.02647`.
6. **Data, legacy code, and weight redistribution limits.** Competition images and masks (`data/public/`), private teacher targets, pre-Gen-3 legacy training pipelines (Phases 1 to 4), trained model weights (`353` local `.pt` checkpoints, including all `10` Gen-3 checkpoints totaling `3.45` GB), and exported float16 test probability maps are excluded from public redistribution under competition data rules, scope boundaries, and repository size limits. Full from-scratch reproduction of the `0.77353` CSV is therefore not self-contained in this release; rebuilding the `0.77353` CSV with `scripts/build_final_submission.py` requires recovering the archived pre-Gen-3 and Gen-3 test probability maps. See [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [NOTICE.md](../NOTICE.md).

## 9. References

1. Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. https://arxiv.org/abs/1505.04597
2. Zhou, Z., Rahman Siddiquee, M. M., Tajbakhsh, N., and Liang, J. (2018). *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA / MICCAI 2018. https://arxiv.org/abs/1807.10165
3. Lin, T.-Y., Dollar, P., Girshick, R., He, K., Hariharan, B., and Belongie, S. (2017). *Feature Pyramid Networks for Object Detection*. CVPR 2017. https://arxiv.org/abs/1612.03144
4. Xiao, T., Liu, Y., Zhou, B., Jiang, Y., and Sun, J. (2018). *Unified Perceptual Parsing for Scene Understanding (UPerNet)*. ECCV 2018. https://arxiv.org/abs/1807.10221
5. Tan, M., and Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019. https://arxiv.org/abs/1905.11946
6. Tan, M., and Le, Q. V. (2021). *EfficientNetV2: Smaller Models and Faster Training*. ICML 2021. https://arxiv.org/abs/2104.00298
7. Wang, J., Sun, K., Cheng, T., Jiang, B., Deng, C., Zhao, Y., Liu, D., Mu, Y., Tan, M., Wang, X., Liu, W., and Xiao, B. (2020). *Deep High-Resolution Representation Learning for Visual Recognition (HRNet)*. IEEE TPAMI 2021. https://arxiv.org/abs/1908.07919
8. Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., and Luo, P. (2021). *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*. NeurIPS 2021. https://arxiv.org/abs/2105.15203
9. Wang, W., Xie, E., Li, X., Fan, D.-P., Song, K., Liang, D., Lu, T., Luo, P., and Shao, L. (2022). *PVT v2: Improved Baselines with Pyramid Vision Transformer*. Computational Visual Media 2022. https://arxiv.org/abs/2106.13797
10. Woo, S., Debnath, S., Hu, R., Chen, X., Liu, Z., Kweon, I. S., and Xie, S. (2023). *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders*. CVPR 2023. https://arxiv.org/abs/2301.00808
11. Yu, W., Si, C., Zhou, P., Luo, M., Zhou, Y., Feng, J., Yan, S., and Wang, X. (2024). *MetaFormer Baselines for Vision (CAFormer)*. IEEE TPAMI 2024. https://arxiv.org/abs/2210.13452
12. Hinton, G., Vinyals, O., and Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. NeurIPS Deep Learning Workshop 2014 / arXiv 2015. https://arxiv.org/abs/1503.02531
13. Ghiasi, G., Cui, Y., Srinivas, A., Qian, R., Lin, T.-Y., Cubuk, E. D., Le, Q. V., and Zoph, B. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*. CVPR 2021. https://arxiv.org/abs/2012.07177
14. Platt, J. C. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers, MIT Press.
15. Polyak, B. T., and Juditsky, A. B. (1992). *Acceleration of Stochastic Approximation by Averaging*. SIAM Journal on Control and Optimization, 30(4), 838-855.
16. Severstal (2019). *Severstal: Steel Defect Detection*. Kaggle Competition Dataset (used strictly as a read-only external reference for source-composition auditing, never for training). https://www.kaggle.com/c/severstal-steel-defect-detection
