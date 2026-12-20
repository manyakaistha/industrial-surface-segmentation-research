"""Tests for Gen-3 Soft-KD, ModelEMA, hybrid Dice, rect-paste protections, Platt calibration, and shipped configs."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch
import cv2

from src.config import Config, HEIGHT, WIDTH, load_config
from src.data.dataset import PseudoLabels, SurfaceDataset
from src.data.rle import rle_encode
from src.losses.segmentation import SegmentationLoss
from src.metrics.calibration import (
    CFG_PLATT_FILL,
    calibrate_teacher_strip,
    decode_platt_candidate,
    dust_prune,
    fill_holes,
    topk,
)
from src.models.segmentation import build_model
import src.training.loop as loop
from src.utils.seed import seed_everything


def _strip(rng):
    img = rng.integers(40, 220, (HEIGHT, WIDTH)).astype(np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 0)


@pytest.fixture
def soft_fixture(tmp_path):
    rng = np.random.default_rng(7)
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    records = []
    for i in range(4):
        iid = f"TR{i}"
        cv2.imwrite(str(tmp_path / "train" / f"{iid}.jpg"), _strip(rng))
        rles = []
        for c in range(4):
            m = np.zeros((HEIGHT, WIDTH), np.uint8)
            if c == i:
                m[20:70, 80 + 40 * i : 180 + 40 * i] = 1
            rles.append(rle_encode(m) if m.any() else "")
        records.append(dict(image_id=iid, fold=i % 2, rles=rles))

    test_ids = [f"TE{i}" for i in range(3)]
    probs_u8 = np.zeros((3, 4, HEIGHT, WIDTH), dtype=np.uint8)
    for i in range(3):
        cv2.imwrite(str(tmp_path / "test" / f"{test_ids[i]}.jpg"), _strip(rng))
        probs_u8[i, i, 20:60, 100:220] = 200
        probs_u8[i, (i + 1) % 4, 20:60, 100:220] = 30
    np.savez_compressed(
        tmp_path / "teacher_soft.npz", image_ids=np.array(test_ids), probs_u8=probs_u8
    )
    (tmp_path / "folds.csv").write_text("image_id,fold,label_combo\n")
    return tmp_path, records, probs_u8


def test_soft_pseudo_labels_memmap_and_pickling(soft_fixture):
    import pickle

    root, _, probs_u8 = soft_fixture
    cfg = Config(
        data_root=str(root),
        output_dir=str(root / "out"),
        pseudo_labels="teacher_soft.npz",
        pseudo_fraction=0.25,
        pseudo_soft=True,
        head="softmax",
    ).validate()
    pl = PseudoLabels(cfg, root / "cache")
    assert len(pl) == 3
    m = pl.mask(1)
    assert m.dtype == np.float32 and m.shape == (4, HEIGHT, WIDTH)
    np.testing.assert_allclose(m, probs_u8[1].astype(np.float32) / 255.0, atol=1e-6)
    reloaded = pickle.loads(pickle.dumps(pl))
    assert reloaded._labels is None
    np.testing.assert_allclose(
        reloaded.mask(0), probs_u8[0].astype(np.float32) / 255.0, atol=1e-6
    )


def test_hybrid_dice_and_soft_masked_forward(soft_fixture):
    root, _, _ = soft_fixture
    cfg = Config(
        data_root=str(root),
        head="softmax",
        dice_reduction="hybrid",
        pseudo_labels="teacher_soft.npz",
        pseudo_fraction=0.25,
        pseudo_soft=True,
        pseudo_kd_pos_weight=[2.0, 2.5, 1.25, 1.25],
    ).validate()
    criterion = SegmentationLoss(cfg)
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32, 64, requires_grad=True)
    target = torch.zeros(2, 4, 32, 64)
    # Sample 0: hard real sample (weight=1.0, is_pseudo=False)
    target[0, 0, 5:15, 10:25] = 1.0
    # Sample 1: soft pseudo sample (weight=0.75, is_pseudo=True); class 1 has 100 px mass (>25), class 2 has 4 px (<25)
    target[1, 1, 5:15, 10:20] = 0.8
    target[1, 2, 0:2, 0:2] = 0.5
    # Verify simplex rescaling branch if sum > 1
    target[1, 0, 5:10, 10:15] = 0.5

    loss, parts = criterion(
        logits,
        target,
        sample_weight=torch.tensor([1.0, 0.75]),
        is_pseudo=torch.tensor([False, True]),
        distributed=False,
    )
    assert torch.isfinite(loss)
    assert {"total", "bce", "dice", "bce_a", "dice_a"}.issubset(parts)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_model_ema_warmup_and_train_fold_selection(soft_fixture, monkeypatch):
    root, records, _ = soft_fixture
    monkeypatch.setattr(loop, "run_metadata", lambda *a, **kw: {"dataset_hashes": {}})
    cfg = Config(
        data_root=str(root),
        folds_path=str(root / "folds.csv"),
        output_dir=str(root / "out"),
        device="cpu",
        encoder="resnet18",
        decoder="Unet",
        encoder_weights="none",
        head="softmax",
        batch_size=2,
        workers=0,
        epochs=2,
        warmup_epochs=1,
        amp=False,
        wandb_mode="disabled",
        calibrate_after_training=False,
        dice_reduction="hybrid",
        ema_decay=0.9,
        pseudo_labels="teacher_soft.npz",
        pseudo_fraction=0.5,
        pseudo_weight=0.75,
        pseudo_soft=True,
    ).validate()

    # Check ModelEMA directly
    tiny = torch.nn.Conv2d(1, 5, 1)
    ema = loop.ModelEMA(tiny, 0.99)
    with torch.no_grad():
        tiny.weight.fill_(2.0)
    ema.update(tiny)
    sd = ema.state_dict_like(tiny)
    assert sd["weight"].dtype == tiny.weight.dtype
    assert not torch.allclose(sd["weight"], tiny.weight)

    summary = loop.train_fold(cfg, 0, records)
    assert summary["val_count"] == 2
    rows = [
        json.loads(line)
        for line in (root / "out" / "fold0" / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    assert "val/ema_selection_score" not in rows[0]
    assert "val/ema_selection_score" in rows[1] and "val/raw_selection_score" in rows[1]
    ckpt = torch.load(
        root / "out" / "fold0" / "best.pt", map_location="cpu", weights_only=False
    )
    assert "ema_selected" in ckpt


def test_rect_paste_on_pseudo_and_protect_rare(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    records = []
    # Record 0 has rare defect_a (channel 0); Record 1 is clean; Record 2 has defect_c donor
    for i in range(4):
        iid = f"R{i}"
        img = np.clip(100 + rng.normal(0, 2, (HEIGHT, WIDTH)), 0, 255).astype(np.uint8)
        rles = ["", "", "", ""]
        if i == 0:
            m = np.zeros((HEIGHT, WIDTH), np.uint8)
            m[20:60, 100:180] = 1
            rles[0] = rle_encode(m)
        elif i >= 2:
            m = np.zeros((HEIGHT, WIDTH), np.uint8)
            m[30:70, 200:260] = 1
            img[m > 0] = 240
            rles[2] = rle_encode(m)
        cv2.imwrite(str(tmp_path / "train" / f"{iid}.png"), img)
        (tmp_path / "train" / f"{iid}.png").rename(tmp_path / "train" / f"{iid}.jpg")
        records.append(dict(image_id=iid, fold=1, rles=rles))

    cv2.imwrite(
        str(tmp_path / "test" / "T0.jpg"), np.full((HEIGHT, WIDTH), 110, dtype=np.uint8)
    )
    probs_u8 = np.zeros((1, 4, HEIGHT, WIDTH), dtype=np.uint8)
    np.savez_compressed(
        tmp_path / "soft.npz", image_ids=np.array(["T0"]), probs_u8=probs_u8
    )

    cfg = Config(
        data_root=str(tmp_path),
        output_dir=str(tmp_path / "out"),
        pseudo_labels="soft.npz",
        pseudo_fraction=0.5,
        pseudo_soft=True,
        head="softmax",
        augmentation=dict(
            rect_paste=1.0,
            rect_paste_on_pseudo=1.0,
            rect_paste_clean_bg=1.0,
            rect_paste_protect_rare=True,
            rect_paste_source="all",
            rect_paste_max=1,
            rect_paste_halo=0.0,
        ),
    ).validate()
    monkeypatch.setattr(SurfaceDataset, "RECT_OFFSET_SD", 0.0)
    monkeypatch.setattr(SurfaceDataset, "RECT_LOG_GAIN_SD", 0.0)
    pl = PseudoLabels(cfg, tmp_path / "cache")
    ds = SurfaceDataset(records, cfg, training=True, pseudo=pl)

    # Record 0 (rare defect_a) must NOT be replaced by clean_bg even when rect_paste_clean_bg=1.0
    np.random.seed(0)
    item0 = ds[0]
    assert item0["mask"][0].sum() > 0

    # Pseudo item (index=len(records)) receives pasted GT defect_c onto test background
    np.random.seed(3)
    item_p = ds[len(records)]
    assert bool(item_p["pseudo"])
    assert item_p["mask"][2].sum() > 0


@pytest.mark.parametrize(
    "encoder,decoder",
    [
        ("resnet18", "UPerNet"),
        ("resnet18", "FPN"),
        ("resnet18", "Segformer"),
    ],
)
def test_supported_decoders_scale2_forward_backward(encoder, decoder):
    cfg = Config(
        encoder=encoder,
        decoder=decoder,
        encoder_weights="none",
        head="softmax",
        input_scale=2,
    )
    model = build_model(cfg, pretrained=False).train()
    x = torch.randn(2, 1, 128, 800)
    y = torch.zeros(2, 4, 128, 800)
    y[0, 0, 20:50, 100:150] = 1.0
    logits = model(x)
    assert logits.shape == (2, 5, 128, 800)
    loss, _ = SegmentationLoss(cfg)(logits, y)
    loss.backward()
    assert torch.isfinite(loss)


def test_platt_calibration_and_non_exclusive_decode():
    p = np.zeros((4, HEIGHT, WIDTH), dtype=np.float32)
    # Strong class a and class c overlapping in one box, plus a ring for hole-fill on class c
    p[0, 20:45, 50:120] = 0.85
    p[2, 20:45, 50:120] = 0.80
    # Ring for hole fill on class c
    p[2, 60:90, 200:260] = 0.90
    p[2, 68:82, 210:250] = 0.05

    u8, present = calibrate_teacher_strip(p)
    assert u8.dtype == np.uint8 and u8.shape == (4, HEIGHT, WIDTH)
    assert int(u8.astype(np.uint16).sum(0).max()) <= 255
    assert present[0] and present[2]
    assert not (u8 == 1).any()
    # Hole inside class c ring receives >= 0.85 floor before quantization
    assert u8[2, 75, 230] >= int(round(0.85 * 255)) - 1

    # decode_platt_candidate decodes per class without cross-class exclusivity assertion
    masks = decode_platt_candidate(p, p, CFG_PLATT_FILL)
    assert masks.dtype == bool and masks.shape == (4, HEIGHT, WIDTH)
    assert masks[0].any() and masks[2].any()
    # Hole at (75, 230) is filled
    assert masks[2, 75, 230]

    ed, thr = topk(np.array([0.9, 0.8, 0.1], dtype=np.float32))
    assert 0 < ed <= 1 and thr >= 0.8
    ring = np.zeros((7, 7), dtype=bool)
    ring[1:6, 1:6] = True
    ring[2:5, 2:5] = False
    assert fill_holes(ring)[3, 3]
    dust = np.zeros((20, 20), dtype=bool)
    dust[0:10, 0:10] = True
    dust[18, 18] = True
    pruned = dust_prune(dust, 0.05)
    assert not pruned[18, 18] and pruned[5, 5]


def test_shipped_configs_validate():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(config_dir.glob("*.json"))
    assert len(files) == 6
    for path in files:
        cfg = load_config(path)
        assert cfg.pseudo_soft is True
        assert cfg.ema_decay == 0.998
        assert cfg.dice_reduction == "hybrid"
        assert cfg.wandb_entity == "" and cfg.wandb_project == ""

    # Legacy/checkpoint configs with removed keys load via Config.from_dict
    loaded = Config.from_dict(
        {
            "head": "softmax",
            "auto_batch": False,
            "detail_basis": "spatial",
            "unknown_key": 1,
        }
    )
    assert loaded.head == "softmax"
