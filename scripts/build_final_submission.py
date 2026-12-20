"""Decode the final research ensemble from ordered, hash-bound probability maps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


from src.data.rle import rle_encode
from src.metrics.calibration import CFG_PLATT_FILL, decode_platt_candidate


MAP_NAMES = (
    "old_base",
    "sf2xpl_f0",
    "sf2xpl_f1",
    "sf2xpl_f2",
    "sf2x_f3",
    "sf2x_f4",
    "b4aug2xpl_f0",
    "b4aug2xpl_f1",
    "b4aug2x_f2",
    "b4aug2x_f3",
    "b4aug2x_f4",
    "b4aug2x_f4s2",
    "wp2x_f0",
    "wp2x_f1",
    "wp2x_f2",
    "wp2x_f3",
    "wp2x_f4",
    "cnx0",
    "cnx1",
    "cnx2",
    "cnx3",
    "cnx4",
    "caf0",
    "caf1",
    "b5_0",
    "b5_1",
    "hr0",
)


def final_probabilities(maps, index):
    M = maps
    i = index
    old_i = np.asarray(M["old_base"][i], np.float32)
    new_dep = (
        0.08
        * (
            np.asarray(M["sf2xpl_f0"][i], np.float32)
            + np.asarray(M["sf2xpl_f1"][i], np.float32)
            + np.asarray(M["sf2xpl_f2"][i], np.float32)
            + np.asarray(M["sf2x_f3"][i], np.float32)
            + np.asarray(M["sf2x_f4"][i], np.float32)
        )
        + 0.1
        * (
            np.asarray(M["b4aug2xpl_f0"][i], np.float32)
            + np.asarray(M["b4aug2xpl_f1"][i], np.float32)
            + np.asarray(M["b4aug2x_f2"][i], np.float32)
            + np.asarray(M["b4aug2x_f3"][i], np.float32)
        )
        + 0.05
        * (
            np.asarray(M["b4aug2x_f4"][i], np.float32)
            + np.asarray(M["b4aug2x_f4s2"][i], np.float32)
        )
        + 0.02
        * (
            np.asarray(M["wp2x_f0"][i], np.float32)
            + np.asarray(M["wp2x_f1"][i], np.float32)
            + np.asarray(M["wp2x_f2"][i], np.float32)
            + np.asarray(M["wp2x_f3"][i], np.float32)
            + np.asarray(M["wp2x_f4"][i], np.float32)
        )
    )
    p_dep = 0.15 * old_i + 0.85 * new_dep
    p_cnx = 0.2 * (
        np.asarray(maps["cnx0"][i], np.float32)
        + np.asarray(maps["cnx1"][i], np.float32)
        + np.asarray(maps["cnx2"][i], np.float32)
        + np.asarray(maps["cnx3"][i], np.float32)
        + np.asarray(maps["cnx4"][i], np.float32)
    )
    p_caf = 0.45 * np.asarray(maps["caf0"][i], np.float32) + 0.55 * np.asarray(
        maps["caf1"][i], np.float32
    )
    p_b5 = 0.45 * np.asarray(maps["b5_0"][i], np.float32) + 0.55 * np.asarray(
        maps["b5_1"][i], np.float32
    )
    p_hr = np.asarray(maps["hr0"][i], np.float32)
    p4 = 0.375 * p_cnx + 0.275 * p_caf + 0.25 * p_b5 + 0.1 * p_hr
    p_t3_68 = 0.48 * p_cnx + 0.32 * p_caf + 0.2 * p_b5
    return 0.32 * p_dep + 0.68 * p4, 0.12 * p_dep + 0.88 * p_t3_68


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    image_ids = manifest["image_ids"]
    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("Manifest requires unique ordered image_ids")
    classes = ["defect_" + c for c in "abcd"]
    with args.template.open(newline="") as stream:
        template = list(csv.DictReader(stream))
    expected = {(iid, c) for iid in image_ids for c in classes}
    actual = [(row["image_id"], row["defect_type"]) for row in template]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(
            "Template must contain exactly one row for each image and class"
        )
    maps = {}
    for name in MAP_NAMES:
        entry = manifest["maps"][name]
        path = args.manifest.parent / entry["path"]
        if entry["image_ids"] != image_ids:
            raise ValueError(f"Image order differs for {name}")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Map digest differs for {name}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(image_ids), 4, 128, 800) or array.dtype not in (
            np.float16,
            np.float32,
        ):
            raise ValueError(f"Expected N x 4 x 128 x 800 float map for {name}")
        maps[name] = array
    encoded = {}
    for index, iid in enumerate(image_ids):
        for name, array in maps.items():
            values = array[index]
            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 1).any()
            ):
                raise ValueError(f"Invalid probabilities for {name}, row {index}")
        presence, shape = final_probabilities(maps, index)
        masks = decode_platt_candidate(presence, shape, CFG_PLATT_FILL)
        encoded.update(
            {(iid, c): rle_encode(mask) or " " for c, mask in zip(classes, masks)}
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["ID", "image_id", "defect_type", "mask_rle"]
        )
        writer.writeheader()
        writer.writerows(
            {**row, "mask_rle": encoded[row["image_id"], row["defect_type"]]}
            for row in template
        )
    print(
        json.dumps(
            {
                "images": len(image_ids),
                "rows": len(template),
                "sha256": sha256(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
