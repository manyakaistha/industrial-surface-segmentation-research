"""Build calibrated soft-target teacher pseudo-labels (.npz) from exported teacher probability maps."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import HEIGHT, WIDTH
from src.metrics.calibration import calibrate_teacher_strip
from src.utils.logging import sha256_file


def _load_prob_source(path):
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            ids = [str(v) for v in z["image_ids"]] if "image_ids" in z else None
            return np.asarray(z["probs"], dtype=np.float32), ids
    return np.load(p, mmap_mode="r"), None


def _resolve_image_ids(n, explicit_ids, data_root, embedded_ids_list):
    candidates = [ids for ids in embedded_ids_list if ids is not None]
    if explicit_ids:
        raw = json.loads(Path(explicit_ids).read_text())
        if isinstance(raw, dict) and "image_ids" in raw:
            raw = raw["image_ids"]
        ids = [str(v) for v in raw]
    elif data_root:
        template = Path(data_root) / "sample_submission.csv"
        with template.open(newline="") as handle:
            ids = sorted({row["image_id"] for row in csv.DictReader(handle)})
    elif candidates:
        ids = candidates[0]
    else:
        raise ValueError(
            "Provide --image-ids, --data-root, or .npz inputs containing image_ids"
        )

    if len(ids) != n:
        raise ValueError(f"Expected {n} image_ids, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image_ids are not allowed")
    for idx, embedded in enumerate(embedded_ids_list):
        if embedded is not None and embedded != ids:
            raise ValueError(f"image_ids mismatch in input #{idx + 1}")
    if data_root and explicit_ids:
        template = Path(data_root) / "sample_submission.csv"
        with template.open(newline="") as handle:
            template_ids = sorted({row["image_id"] for row in csv.DictReader(handle)})
        if template_ids != ids:
            raise ValueError(
                "explicit --image-ids do not match sorted sample_submission.csv IDs"
            )
    return ids


def build_soft_teacher(
    prob_paths, output_path, weights=None, image_ids=None, data_root=None
):
    """Calibrate and quantize blended teacher maps (N, 4, H, W) into a Soft-KD npz."""
    if not prob_paths:
        raise ValueError("At least one --probs map is required")
    sources = [_load_prob_source(p) for p in prob_paths]
    arrays = [s[0] for s in sources]
    n = arrays[0].shape[0]
    for arr in arrays:
        if arr.shape != (n, 4, HEIGHT, WIDTH):
            raise ValueError(
                f"Expected shape ({n}, 4, {HEIGHT}, {WIDTH}), got {arr.shape}"
            )

    if weights is None:
        weights = [1.0 / len(arrays)] * len(arrays)
    if len(weights) != len(arrays):
        raise ValueError("Number of --weights must match --probs")
    weights = [float(w) for w in weights]
    if any((not math.isfinite(w)) or w < 0.0 for w in weights):
        raise ValueError("All weights must be finite and non-negative")
    if abs(sum(weights) - 1.0) > 1e-5:
        raise ValueError(f"Weights must sum to 1.0, got {sum(weights)}")

    ids = _resolve_image_ids(n, image_ids, data_root, [s[1] for s in sources])

    probs_u8 = np.zeros((n, 4, HEIGHT, WIDTH), dtype=np.uint8)
    present_all = np.zeros((n, 4), dtype=bool)
    clean_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        p_dep = np.zeros((4, HEIGHT, WIDTH), dtype=np.float32)
        for arr, w in zip(arrays, weights):
            a_i = np.asarray(arr[i], dtype=np.float32)
            if (
                not np.isfinite(a_i).all()
                or float(a_i.min()) < 0.0
                or float(a_i.max()) > 1.0
            ):
                raise ValueError(
                    f"Input probabilities must be finite and within [0, 1] (row {i})"
                )
            p_dep += w * a_i
        u8, pres = calibrate_teacher_strip(p_dep)
        probs_u8[i] = u8
        present_all[i] = pres
        clean_mask[i] = (not pres.any()) and (float(p_dep.max()) < 0.15)

    assert int(probs_u8.astype(np.uint16).sum(1).max()) <= 255
    meta = dict(
        images=n,
        sources=[dict(name=Path(p).name, sha256=sha256_file(p)) for p in prob_paths],
        weights=weights,
        present_rates=dict(zip("abcd", present_all.mean(0).round(5).tolist())),
        clean_strip_count=int(clean_mask.sum()),
        nonzero_pixel_channel_fraction=round(float((probs_u8 > 0).mean()), 6),
        mean_soft_mass_per_class=[
            round(float(probs_u8[:, c].mean() / 255.0), 6) for c in range(4)
        ],
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        image_ids=np.array(ids),
        probs_u8=probs_u8,
        present=present_all,
        clean_mask=clean_mask,
        meta=np.array(json.dumps(meta)),
    )
    meta["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    meta["size_mb"] = round(out.stat().st_size / (1024 * 1024), 2)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def distill_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probs",
        nargs="+",
        required=True,
        help="One or more (N, 4, 128, 800) .npy or .npz probability maps",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Blend weights matching --probs (default uniform)",
    )
    parser.add_argument(
        "--image-ids", help="JSON list (or dict with image_ids) matching map rows"
    )
    parser.add_argument(
        "--data-root",
        help="Dataset root with sample_submission.csv for sorted test IDs",
    )
    parser.add_argument("--output", required=True, help="Output .npz path")
    args = parser.parse_args()
    meta = build_soft_teacher(
        args.probs, args.output, args.weights, args.image_ids, args.data_root
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    distill_main()
