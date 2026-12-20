"""Checkpoint inference, single-image quickstart, and strictly validated competition CSV generation."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
import numpy as np
import torch
import cv2
from tqdm.auto import tqdm
from src.config import Config, CLASSES, HEIGHT, WIDTH, load_config
from src.data.dataset import SurfaceDataset, read_rows, load_records
from src.data.rle import rle_decode, rle_encode
from src.data.transforms import normalize_image
from src.models.segmentation import build_model, probabilities
from src.metrics.segmentation import postprocess, image_scores, summarize_scores
from src.training.loop import make_loader, forward_probabilities, configure_cuda_model
from src.utils.seed import select_device, seed_everything
from src.utils.logging import sha256_file


def validate_submission(path, template_path):
    expected = read_rows(template_path)
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ID", "image_id", "defect_type", "mask_rle"]:
            raise ValueError("wrong submission headers")
        rows = list(reader)
    if len(rows) != 12000 or len(expected) != 12000:
        raise ValueError("need 12,000 predictions plus header")
    pairs = {(r["image_id"], r["defect_type"]) for r in rows}
    if len(pairs) != 12000 or len({r["image_id"] for r in rows}) != 3000:
        raise ValueError("incomplete/duplicate submission pairs")
    masks = {}
    for r, e in zip(rows, expected):
        if (
            any(not r[k] or r[k] != e[k] for k in ("ID", "image_id", "defect_type"))
            or r["defect_type"] not in CLASSES
        ):
            raise ValueError("submission identifiers/order differ from sample")
        if (
            r["mask_rle"] is None
            or r["mask_rle"] == ""
            or r["mask_rle"].strip().lower() in ("nan", "none", "null")
        ):
            raise ValueError("invalid missing RLE")
        if not r["mask_rle"].strip() and r["mask_rle"] != " ":
            raise ValueError(
                "empty masks must use a single space, matching sample_submission.csv"
            )
        mask = rle_decode(r["mask_rle"], clamp=False)
        if rle_encode(mask) != r["mask_rle"].strip():
            raise ValueError("noncanonical RLE or failed roundtrip")
        seen = masks.setdefault(r["image_id"], np.zeros((128, 800), bool))
        if np.any(seen & mask.astype(bool)):
            raise ValueError("overlapping class predictions")
        seen |= mask.astype(bool)
    with Path(path).open() as handle:
        if sum(1 for _ in handle) != 12001:
            raise ValueError("expected 12,001 physical CSV lines")
    return dict(rows=12000, lines=12001, images=3000, valid=True)


def load_predictors(checkpoints, cfg):
    cv2.setNumThreads(cfg.opencv_threads)
    device = select_device(cfg.device)
    models, configs = [], []
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved = Config.from_dict(checkpoint["config"])
        if configs and (
            saved.clahe,
            saved.std_floor,
            saved.norm_steel_only,
            saved.head,
        ) != (
            configs[0].clahe,
            configs[0].std_floor,
            configs[0].norm_steel_only,
            configs[0].head,
        ):
            raise ValueError(
                "ensemble requires matching preprocessing/head; combine different recipes explicitly"
            )
        model = build_model(saved, pretrained=False).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        model = configure_cuda_model(model, cfg, device)
        models.append(model)
        configs.append(saved)
    if not models:
        raise ValueError("at least one checkpoint required")
    effective = Config.from_dict(cfg.snapshot())
    effective.clahe = configs[0].clahe
    effective.std_floor = configs[0].std_floor
    effective.norm_steel_only = configs[0].norm_steel_only
    effective.head = configs[0].head
    return models, effective, device


def read_checkpoint_calibration(checkpoint):
    path = Path(checkpoint).parent / "calibration.json"
    calibration = json.loads(path.read_text())
    if calibration.get("checkpoint_sha256") != sha256_file(checkpoint):
        raise ValueError(
            "calibration does not match checkpoint; rerun --calibrate-only for best.pt or supply explicit settings"
        )
    return calibration


@torch.inference_mode()
def predict_image(checkpoints, cfg, image_path, use_calibration=True, hvflip=False):
    """Run checkpoint inference on a single (128, 800) grayscale strip and return RLEs and pixel counts."""
    seed_everything(cfg.seed, cfg.deterministic)
    models, effective, device = load_predictors(checkpoints, cfg)
    if use_calibration:
        if len(checkpoints) != 1:
            raise ValueError(
                "ensemble calibration must be explicitly supplied; use --defaults or explicit thresholds"
            )
        calibration = read_checkpoint_calibration(checkpoints[0])
        effective.thresholds, effective.min_area = (
            calibration["thresholds"],
            calibration["min_area"],
        )
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (HEIGHT, WIDTH):
        raise ValueError(f"unreadable or wrong shape ({HEIGHT}, {WIDTH}): {image_path}")
    x = torch.from_numpy(
        np.ascontiguousarray(normalize_image(image, effective)[None, None])
    ).to(device)
    if hvflip:
        views = [(), (-1,), (-2,), (-2, -1)]
        probs = sum(
            (
                sum(
                    probabilities(model(x.flip(d) if d else x).float(), effective.head)
                    for model in models
                )
                / len(models)
            ).flip(d)
            if d
            else (
                sum(probabilities(model(x).float(), effective.head) for model in models)
                / len(models)
            )
            for d in views
        ) / len(views)
    else:
        probs = sum(
            forward_probabilities(model, x, effective) for model in models
        ) / len(models)
    p = probs[0].cpu().numpy()
    mask = postprocess(p, effective.thresholds, effective.min_area, effective.head)
    return dict(
        image=str(image_path),
        checkpoints=[str(p_) for p_ in checkpoints],
        head=effective.head,
        tta="hvflip" if hvflip else ("hflip" if effective.tta else "none"),
        thresholds=list(effective.thresholds),
        min_area=list(effective.min_area),
        predictions={
            cls: dict(
                pixels=int(mask[c].sum()),
                max_prob=round(float(p[c].max()), 6),
                rle=rle_encode(mask[c]) or " ",
            )
            for c, cls in enumerate(CLASSES)
        },
    )


@torch.inference_mode()
def predict(checkpoints, cfg, output="submission.csv", use_calibration=True):
    seed_everything(cfg.seed, cfg.deterministic)
    models, effective, device = load_predictors(checkpoints, cfg)
    if use_calibration:
        if len(checkpoints) != 1:
            raise ValueError(
                "ensemble calibration must be explicitly supplied; use_calibration=False"
            )
        calibration = read_checkpoint_calibration(checkpoints[0])
        effective.thresholds, effective.min_area = (
            calibration["thresholds"],
            calibration["min_area"],
        )
    template_path = Path(cfg.data_root) / "sample_submission.csv"
    template = read_rows(template_path)
    ids = sorted({r["image_id"] for r in template})
    if len(ids) != 3000 or len(template) != 12000:
        raise ValueError("wrong test template cardinality")
    ds = SurfaceDataset([dict(image_id=i) for i in ids], effective, test=True)
    encoded = {}
    for batch in tqdm(
        make_loader(ds, effective),
        desc="Test inference + RLE",
        unit="batch",
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        x = batch["image"].to(device, non_blocking=device.type == "cuda")
        probs = sum(
            forward_probabilities(model, x, effective) for model in models
        ) / len(models)
        for image_id, p in zip(batch["image_id"], probs.cpu().numpy()):
            mask = postprocess(
                p, effective.thresholds, effective.min_area, effective.head
            )
            for c, cls in enumerate(CLASSES):
                encoded[(image_id, cls)] = rle_encode(mask[c])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["ID", "image_id", "defect_type", "mask_rle"]
        )
        writer.writeheader()
        for r in template:
            writer.writerow(
                dict(r, mask_rle=encoded[(r["image_id"], r["defect_type"])] or " ")
            )
    print(
        f"Inference complete; checking headers, row count, RLE and overlaps in {output}...",
        flush=True,
    )
    validation = validate_submission(output, template_path)
    output.with_suffix(".metadata.json").write_text(
        json.dumps(
            dict(
                checkpoints=[str(p) for p in checkpoints],
                tta=cfg.tta,
                thresholds=effective.thresholds,
                min_area=effective.min_area,
                head=effective.head,
                clahe=effective.clahe,
                validation=validation,
            ),
            indent=2,
        )
    )
    print(f"Validated {output}: {validation}", flush=True)
    return output


@torch.inference_mode()
def evaluate_candidate(checkpoints, cfg, fold=0, use_calibration=True):
    models, effective, device = load_predictors(checkpoints, cfg)
    for path in checkpoints:
        if torch.load(path, map_location="cpu", weights_only=False)["fold"] != fold:
            raise ValueError(
                "candidate evaluation requires every checkpoint to hold out requested fold"
            )
    if use_calibration:
        if len(checkpoints) != 1:
            raise ValueError("supply ensemble thresholds explicitly")
        calibration = read_checkpoint_calibration(checkpoints[0])
        effective.thresholds, effective.min_area = (
            calibration["thresholds"],
            calibration["min_area"],
        )
    records = [r for r in load_records(cfg) if r["fold"] == fold]
    ds = SurfaceDataset(records, effective)
    rows = {k: [] for k in ("dice", "iou", "tp", "pred_area", "gt_area")}
    for batch in tqdm(
        make_loader(ds, effective),
        desc=f"Candidate validation fold {fold}",
        unit="batch",
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        x = batch["image"].to(device, non_blocking=device.type == "cuda")
        probs = (
            (
                sum(forward_probabilities(model, x, effective) for model in models)
                / len(models)
            )
            .cpu()
            .numpy()
        )
        for p, y in zip(probs, batch["mask"].numpy()):
            scores = image_scores(
                postprocess(
                    p, effective.thresholds, effective.min_area, effective.head
                )[None],
                y[None],
            )
            for k in rows:
                rows[k].append(scores[k][0])
    return summarize_scores({k: np.stack(v) for k, v in rows.items()})


def predict_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--config")
    parser.add_argument("--data-root")
    parser.add_argument("--folds-path")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument(
        "--image",
        help="Run single-strip inference on one (128, 800) image and print JSON RLEs",
    )
    parser.add_argument("--thresholds", nargs=4, type=float)
    parser.add_argument("--min-area", nargs=4, type=int)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument(
        "--hvflip", action="store_true", help="Use 4-view H/V flip TTA in --image mode"
    )
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Use explicit config/default thresholds instead of checkpoint calibration",
    )
    parser.add_argument("--evaluate-fold", type=int)
    args = parser.parse_args()
    cfg = load_config(
        args.config,
        data_root=args.data_root,
        folds_path=args.folds_path,
        device=args.device,
        batch_size=args.batch_size,
        thresholds=args.thresholds,
        min_area=args.min_area,
        tta=args.tta,
    )
    calibration = not (
        args.defaults or args.thresholds is not None or args.min_area is not None
    )
    if args.image:
        result = predict_image(
            args.checkpoint, cfg, args.image, calibration, hvflip=args.hvflip
        )
        if args.output != "submission.csv":
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    elif args.evaluate_fold is not None:
        print(
            json.dumps(
                evaluate_candidate(
                    args.checkpoint, cfg, args.evaluate_fold, calibration
                ),
                indent=2,
            )
        )
    else:
        predict(args.checkpoint, cfg, args.output, calibration)


if __name__ == "__main__":
    predict_main()
