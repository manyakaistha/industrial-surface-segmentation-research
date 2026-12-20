import csv

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.data.dataset import SurfaceDataset
from src.data.rle import rle_encode

EMPTY = ""


def make_split(tmp_path, n=12):
    """n strips: flat background 100 + mild noise; odd strips carry one bright (250) class-(i%4) rectangle."""
    (tmp_path / "train").mkdir()
    rng = np.random.default_rng(0)
    records = []
    for i in range(n):
        image = np.clip(100 + rng.normal(0, 2, (128, 800)), 0, 255).astype(np.uint8)
        rles = [EMPTY] * 4
        if i % 2:
            m = np.zeros((128, 800), np.uint8)
            m[30:70, 100 + 20 * i : 160 + 20 * i] = 1
            image[m > 0] = 250
            rles[i % 4] = rle_encode(m)
        cv2.imwrite(str(tmp_path / "train" / f"id{i}.png"), image)
        (tmp_path / "train" / f"id{i}.png").rename(
            tmp_path / "train" / f"id{i}.jpg"
        )  # lossless PNG bytes, .jpg name
        records.append(dict(image_id=f"id{i}", fold=i % 5, rles=rles))
    return records


def cfg_for(tmp_path, **aug):
    return load_config(
        None,
        data_root=str(tmp_path),
        augmentation=dict(
            hflip=0.5, vflip=0.5, gamma=0.2, contrast=0.2, noise=0.1, **aug
        ),
    )


def batch(ds, seed):
    np.random.seed(seed)
    return [ds[i] for i in range(len(ds))]


def test_default_off_is_identity_and_keeps_rng_stream(tmp_path):
    records = make_split(tmp_path)
    base = SurfaceDataset(records, cfg_for(tmp_path), training=True)
    off = SurfaceDataset(
        records,
        cfg_for(tmp_path, rect_paste=0, rect_paste_max=3, rect_paste_source="all"),
        training=True,
    )
    a, b = batch(base, 7), batch(off, 7)
    after_a = np.random.get_state()[1].copy()
    np.random.seed(7)
    [off[i] for i in range(len(off))]
    assert np.array_equal(after_a, np.random.get_state()[1])
    for x, y in zip(a, b):
        assert np.array_equal(
            x["image"].numpy(), y["image"].numpy()
        ) and np.array_equal(x["mask"].numpy(), y["mask"].numpy())
    assert not hasattr(off, "_rect_bank")


@pytest.mark.parametrize("halo", [0.0, 1.0])
def test_paste_keeps_image_and_mask_aligned(tmp_path, monkeypatch, halo):
    records = make_split(tmp_path)
    monkeypatch.setattr(SurfaceDataset, "RECT_OFFSET_SD", 0.0)
    monkeypatch.setattr(SurfaceDataset, "RECT_LOG_GAIN_SD", 0.0)
    ds = SurfaceDataset(
        records,
        cfg_for(
            tmp_path,
            rect_paste=1,
            rect_paste_max=3,
            rect_paste_source="all",
            rect_paste_halo=halo,
        ),
        training=True,
    )
    np.random.seed(0)
    pasted = 0
    for trial in range(30):
        image = ds.raw_image(0)  # clean strip
        mask = np.zeros((4, 128, 800), np.float32)
        out, labels = ds.rect_paste(image, mask, 0)
        assert out.shape == (128, 800) and out.dtype == np.uint8
        assert labels.shape == (4, 128, 800) and set(np.unique(labels)) <= {0.0, 1.0}
        assert labels.sum(0).max() <= 1  # one class per pixel (donors are single-label)
        fg = labels.max(0) > 0
        if fg.any():
            pasted += 1
            assert out[fg].min() >= 235  # every labelled pixel shows the bright defect
            assert (out >= 235).sum() <= fg.sum() + 2  # no unlabelled bright pixels
            assert ds.last_rect_donors and 0 not in ds.last_rect_donors
    assert pasted >= 20


def test_donors_come_only_from_this_split(tmp_path):
    records = make_split(tmp_path, n=16)
    train = [r for r in records if r["fold"] != 0]
    val_ids = {r["image_id"] for r in records if r["fold"] == 0}
    assert any(any(v for v in r["rles"]) for r in records if r["fold"] == 0)
    ds = SurfaceDataset(
        train,
        cfg_for(tmp_path, rect_paste=1, rect_paste_max=3, rect_paste_source="all"),
        training=True,
    )
    bank, probs, clean = ds._rect_donors()
    assert {train[e[0]]["image_id"] for c in bank for e in bank[c]}.isdisjoint(val_ids)
    np.random.seed(1)
    used = set()
    for i in range(len(ds)):
        ds[i]
        used |= {train[d]["image_id"] for d in ds.last_rect_donors}
    assert used and used.isdisjoint(val_ids)


def test_other_source_filter(tmp_path):
    records = make_split(tmp_path)
    path = tmp_path / "membership.csv"
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["image_id", "split", "source", "best_cos"])
        for r in records:
            w.writerow(
                [
                    r["image_id"],
                    "train",
                    "other" if r["image_id"] in ("id1", "id2", "id4") else "severstal",
                    0,
                ]
            )
    ds = SurfaceDataset(
        records,
        cfg_for(
            tmp_path,
            rect_paste=1,
            rect_paste_source="other",
            rect_paste_membership=str(path),
        ),
        training=True,
    )
    bank, probs, clean = ds._rect_donors()
    assert {records[e[0]]["image_id"] for c in bank for e in bank[c]} == {"id1"}
    assert {records[i]["image_id"] for i in clean} == {"id2", "id4"}
