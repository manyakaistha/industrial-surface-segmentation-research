import cv2
import numpy as np
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor


def component_areas(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8
    )
    return labels, stats[1:count, cv2.CC_STAT_AREA]


def postprocess(probs, thresholds, min_area, head="sigmoid"):
    """Validate and predict with identical threshold/exclusivity/component semantics."""
    eligible = probs >= np.asarray(thresholds)[:, None, None]
    if head == "softmax":
        bg = np.maximum(0, 1 - probs.sum(axis=0, keepdims=True))
        winners = np.concatenate((bg, probs), axis=0).argmax(axis=0) - 1
    else:
        winners = np.where(eligible, probs, -1).argmax(axis=0)
    masks = eligible & (np.arange(4)[:, None, None] == winners)
    for c in range(4):
        if min_area[c] > 0 and masks[c].any():
            labels, areas = component_areas(masks[c])
            keep = np.concatenate(([False], areas >= min_area[c]))
            masks[c] = keep[labels]
    return masks


def image_scores(pred, target):
    p, y = np.asarray(pred, bool), np.asarray(target, bool)
    axes = tuple(range(2, p.ndim))
    intersection = (p & y).sum(axis=axes, dtype=np.float64)
    pa, ya = p.sum(axis=axes, dtype=np.float64), y.sum(axis=axes, dtype=np.float64)
    total = pa + ya
    dice = np.divide(2 * intersection, total, out=np.ones_like(total), where=total > 0)
    union = total - intersection
    iou = np.divide(intersection, union, out=np.ones_like(union), where=union > 0)
    return dict(dice=dice, iou=iou, tp=intersection, pred_area=pa, gt_area=ya)


def summarize_scores(scores):
    dice, iou, tp, pa, ya = (
        scores[k] for k in ("dice", "iou", "tp", "pred_area", "gt_area")
    )
    result = dict(
        dice_mean=float(dice.mean()),
        iou_mean=float(iou.mean()),
        precision=float(tp.sum() / pa.sum()) if pa.sum() else 1.0,
        recall=float(tp.sum() / ya.sum()) if ya.sum() else 1.0,
    )
    clean = ya.sum(1) == 0
    result["clean_image_perfect_rate"] = (
        float((pa[clean].sum(1) == 0).mean()) if clean.any() else 1.0
    )
    result["clean_image_count"] = int(clean.sum())
    for c, suffix in enumerate("abcd"):
        empty, positive = ya[:, c] == 0, ya[:, c] > 0
        result[f"dice_{suffix}"] = float(dice[:, c].mean())
        result[f"iou_{suffix}"] = float(iou[:, c].mean())
        result[f"fp_rate_on_empty_{suffix}"] = (
            float((pa[empty, c] > 0).mean()) if empty.any() else 0.0
        )
        result[f"positive_dice_{suffix}"] = (
            float(dice[positive, c].mean()) if positive.any() else 0.0
        )
        result[f"positive_count_{suffix}"] = int(positive.sum())
        result[f"empty_count_{suffix}"] = int(empty.sum())
    return result


def competition_score_estimates(scores, canvas_pixels=128 * 800):
    """Two EXPLICIT estimates: organizer publishes weights but not full scorer formulas.

    Foreground Dice is averaged over GT-positive image/class pairs. The FP term
    is either empty-pair specificity or one minus mean false-positive pixel fraction.
    Neither estimate is claimed to exactly reproduce the Kaggle leaderboard.
    """
    dice, pa, ya = (np.asarray(scores[k]) for k in ("dice", "pred_area", "gt_area"))
    positive, empty = ya > 0, ya == 0
    fg = float(dice[positive].mean()) if positive.any() else 0.0
    specificity = float((pa[empty] == 0).mean()) if empty.any() else 1.0
    pixel_fp = float(1 - (pa[empty] / canvas_pixels).mean()) if empty.any() else 1.0
    return dict(
        foreground_dice=fg,
        empty_pair_accuracy=specificity,
        false_positive_pixel_score=pixel_fp,
        score_pair_proxy=0.7 * fg + 0.3 * specificity,
        score_pixel_proxy=0.7 * fg + 0.2 * pixel_fp + 0.1 * specificity,
    )


def evaluate_probabilities(probs, targets, thresholds, min_area, head):
    scores = {key: [] for key in ("dice", "iou", "tp", "pred_area", "gt_area")}
    for p, y in tqdm(
        zip(probs, targets),
        total=len(probs),
        desc="Scoring validation masks",
        unit="image",
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        row = image_scores(
            postprocess(p.astype(np.float32), thresholds, min_area, head)[None], y[None]
        )
        for key in scores:
            scores[key].append(row[key][0])
    scores = {k: np.stack(v) for k, v in scores.items()}
    return summarize_scores(scores) | competition_score_estimates(
        scores, canvas_pixels=int(np.prod(targets.shape[-2:]))
    ), scores


def dice_for_area_maps(probs, targets, thresholds, area_maps, head, workers=0):
    """Exact Dice for multiple area filters, reusing each connected-component decomposition."""
    if workers > 1 and len(probs) >= 64:
        boundaries = np.linspace(0, len(probs), workers + 1, dtype=int)
        spans = [(a, b) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    dice_for_area_maps,
                    probs[a:b],
                    targets[a:b],
                    thresholds,
                    area_maps,
                    head,
                    0,
                )
                for a, b in spans
            ]
            means = [future.result() for future in futures]
        return np.average(np.stack(means), axis=0, weights=[b - a for a, b in spans])
    dices = np.ones((len(area_maps), len(probs), 4), np.float64)
    for i, (p, y) in enumerate(zip(probs, targets)):
        raw = postprocess(p.astype(np.float32), thresholds, [0] * 4, head)
        for c in range(4):
            gt_area = float(y[c].sum())
            labels, areas = component_areas(raw[c])
            # Sum GT intersections inside each predicted component; label 0 is background.
            intersections = np.bincount(
                labels[y[c].astype(bool)], minlength=len(areas) + 1
            )[1:]
            for j, area_map in enumerate(area_maps):
                keep = areas >= area_map[c]
                pred_area = float(areas[keep].sum())
                overlap = float(intersections[keep].sum())
                total = gt_area + pred_area
                dices[j, i, c] = 2 * overlap / total if total else 1.0
    return dices.mean(axis=(1, 2))


def calibrate(probs, targets, cfg, logger=None):
    cv2.setNumThreads(cfg.opencv_threads)
    if cfg.calibration_objective == "score_pair_proxy":
        return calibrate_competition_estimate(
            probs,
            targets,
            cfg,
            dict(thresholds=cfg.thresholds, min_area=cfg.min_area),
            cfg.threshold_grid,
            cfg.area_grid,
            cfg.calibration_rounds,
            logger,
        )
    thresholds, areas = list(cfg.thresholds), list(cfg.min_area)
    base, _ = evaluate_probabilities(probs, targets, thresholds, areas, cfg.head)
    curve = []
    for tau in tqdm(
        cfg.threshold_grid,
        desc="Calibration: threshold sweep",
        unit="threshold",
        dynamic_ncols=True,
    ):
        mean = dice_for_area_maps(
            probs, targets, [tau] * 4, [cfg.min_area], cfg.head, cfg.calibration_workers
        )[0]
        curve.append([float(tau), float(mean)])
    print("Calibration: evaluating minimum-area sweep...", flush=True)
    area_scores = dice_for_area_maps(
        probs,
        targets,
        cfg.thresholds,
        [[a] * 4 for a in cfg.area_grid],
        cfg.head,
        cfg.calibration_workers,
    )
    area_curve = [[int(a), float(s)] for a, s in zip(cfg.area_grid, area_scores)]
    best_score = base["dice_mean"]
    trials = []
    for round_id in range(cfg.calibration_rounds):
        for c in range(4):
            best = (best_score, thresholds[c], areas[c])
            for tau in tqdm(
                cfg.threshold_grid,
                desc=f"Calibration round {round_id + 1}/{cfg.calibration_rounds} class {'abcd'[c]}",
                unit="threshold",
                dynamic_ncols=True,
            ):
                th = thresholds.copy()
                th[c] = tau
                area_maps = []
                for area in cfg.area_grid:
                    ar = areas.copy()
                    ar[c] = area
                    area_maps.append(ar)
                means = dice_for_area_maps(
                    probs, targets, th, area_maps, cfg.head, cfg.calibration_workers
                )
                for area, mean in zip(cfg.area_grid, means):
                    trials.append([round_id, c, float(tau), int(area), float(mean)])
                    if mean > best[0] + 1e-12:
                        best = (float(mean), tau, area)
            best_score, thresholds[c], areas[c] = best
    if logger:
        logger.log_sweeps(curve, area_curve, trials)
    return dict(
        thresholds=thresholds,
        min_area=areas,
        fixed_dice=base["dice_mean"],
        tuned_dice=best_score,
        threshold_curve=curve,
        area_curve=area_curve,
        trials=trials,
    )


def search_area_variant_scores(
    probs, targets, thresholds, areas, class_index, area_grid, head, workers=4
):
    """Exact full-pair statistics for component-area variants, sharing decomposition."""
    if workers > 1 and len(probs) >= 64:
        edges = np.linspace(0, len(probs), workers + 1, dtype=int)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    search_area_variant_scores,
                    probs[a:b],
                    targets[a:b],
                    thresholds,
                    areas,
                    class_index,
                    area_grid,
                    head,
                    0,
                )
                for a, b in zip(edges[:-1], edges[1:])
                if b > a
            ]
            chunks = [f.result() for f in futures]
        return {k: np.concatenate([s[k] for s in chunks], axis=1) for k in chunks[0]}
    keys = ("dice", "iou", "tp", "pred_area", "gt_area")
    result = {k: np.empty((len(area_grid), len(probs), 4), np.float64) for k in keys}
    raw_areas = list(areas)
    raw_areas[class_index] = 0
    for i, (p, y) in enumerate(zip(probs, targets)):
        masks = postprocess(p, thresholds, raw_areas, head)
        scores = image_scores(masks[None], y[None])
        for k in keys:
            result[k][:, i, :] = scores[k][0]
        labels, sizes = component_areas(masks[class_index])
        intersections = np.bincount(
            labels[y[class_index].astype(bool)], minlength=len(sizes) + 1
        )[1:]
        gt = float(y[class_index].sum())
        for j, area in enumerate(area_grid):
            keep = sizes >= area
            pa = float(sizes[keep].sum())
            tp = float(intersections[keep].sum())
            total = gt + pa
            union = total - tp
            result["pred_area"][j, i, class_index] = pa
            result["tp"][j, i, class_index] = tp
            result["dice"][j, i, class_index] = 2 * tp / total if total else 1.0
            result["iou"][j, i, class_index] = tp / union if union else 1.0
    return result


def calibrate_competition_estimate(
    probs, targets, cfg, initial, threshold_grid, area_grid, rounds=1, logger=None
):
    """Coordinate search maximizing pair-specificity proxy, with pixel proxy reported."""
    thresholds, areas = list(initial["thresholds"]), list(initial["min_area"])
    base, scores = evaluate_probabilities(probs, targets, thresholds, areas, cfg.head)
    base.update(competition_score_estimates(scores))
    best = base["score_pair_proxy"]
    trials = []
    for round_id in range(rounds):
        for c in range(4):
            chosen = (best, thresholds[c], areas[c])
            for tau in tqdm(
                threshold_grid,
                desc=f"Weighted estimate round {round_id + 1}, class {'abcd'[c]}",
                unit="threshold",
                dynamic_ncols=True,
            ):
                th = thresholds.copy()
                th[c] = tau
                variants = search_area_variant_scores(
                    probs,
                    targets,
                    th,
                    areas,
                    c,
                    area_grid,
                    cfg.head,
                    cfg.calibration_workers,
                )
                for j, area in enumerate(area_grid):
                    estimates = competition_score_estimates(
                        {k: v[j] for k, v in variants.items()}
                    )
                    trials.append(
                        dict(
                            round=round_id,
                            cls="abcd"[c],
                            threshold=float(tau),
                            min_area=int(area),
                            **estimates,
                        )
                    )
                    if estimates["score_pair_proxy"] > chosen[0] + 1e-12:
                        chosen = (estimates["score_pair_proxy"], float(tau), int(area))
            best, thresholds[c], areas[c] = chosen
            print(
                f"Class {'abcd'[c]}: tau={thresholds[c]:.2f}, area={areas[c]}, estimated score={best:.5f}",
                flush=True,
            )
    metrics, scores = evaluate_probabilities(
        probs, targets, thresholds, areas, cfg.head
    )
    metrics.update(competition_score_estimates(scores))
    threshold_curve, area_curve = [], []
    if logger is not None:
        # Fixed shared-threshold/area curves are diagnostics; coordinate trials select
        # the exclusive per-class pipeline. Compute each candidate once for both metrics.
        for tau in tqdm(
            threshold_grid,
            desc="Weighted calibration: threshold curve",
            unit="threshold",
        ):
            m, _ = evaluate_probabilities(
                probs, targets, [tau] * 4, cfg.min_area, cfg.head
            )
            threshold_curve.append([float(tau), m["score_pair_proxy"], m["dice_mean"]])
        for area in tqdm(
            area_grid, desc="Weighted calibration: area curve", unit="area"
        ):
            m, _ = evaluate_probabilities(
                probs, targets, cfg.thresholds, [area] * 4, cfg.head
            )
            area_curve.append([int(area), m["score_pair_proxy"], m["dice_mean"]])
        logger.log_sweeps(
            [r[:2] for r in threshold_curve],
            [r[:2] for r in area_curve],
            [
                [
                    r["round"],
                    "abcd".index(r["cls"]),
                    r["threshold"],
                    r["min_area"],
                    r["score_pair_proxy"],
                ]
                for r in trials
            ],
            metric="score_pair_proxy",
        )
        logger.log_sweeps(
            [[r[0], r[2]] for r in threshold_curve],
            [[r[0], r[2]] for r in area_curve],
            [],
        )
    return dict(
        thresholds=thresholds,
        min_area=areas,
        initial_metrics=base,
        metrics=metrics,
        trials=trials,
        fixed_dice=base["dice_mean"],
        tuned_dice=metrics["dice_mean"],
        threshold_curve=threshold_curve,
        area_curve=area_curve,
        objective="score_pair_proxy",
        scorer_exact=False,
        selection_biased=True,
    )
