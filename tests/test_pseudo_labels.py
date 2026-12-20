"""Pseudo-label self-training: ignore/weight loss, sampler mix, augmentation, and default-off identity (CPU)."""

import cv2
import numpy as np
import pytest
import torch
from src.config import Config, HEIGHT, WIDTH
from src.data.dataset import SurfaceDataset, PseudoLabels
from src.data.rle import rle_encode
from src.data.sampler import PseudoMixSampler
from src.losses.segmentation import SegmentationLoss
from src.models.segmentation import build_model
from src.training.loop import make_loader, train_epoch, training_dataset
from src.utils.seed import seed_everything


def strip(rng):
    image = rng.integers(40, 220, (HEIGHT, WIDTH)).astype(np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 0)


@pytest.fixture
def fake(tmp_path):
    """Data root with 4 labelled train strips and 3 unlabeled test strips + a 3-image pseudo npz."""
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        (tmp_path / split).mkdir()
    records = []
    for i in range(4):
        image_id = f"TRAIN{i}"
        cv2.imwrite(str(tmp_path / "train" / f"{image_id}.jpg"), strip(rng))
        rles = []
        for c in range(4):
            m = np.zeros((HEIGHT, WIDTH), np.uint8)
            if c == i:
                m[20 + 5 * i : 60 + 5 * i, 100 * (i + 1) : 100 * (i + 1) + 80] = 1
            rles.append(rle_encode(m) if m.any() else "")
        records.append(dict(image_id=image_id, fold=1, rles=rles))
    ids = [f"TEST{i}" for i in range(3)]
    label = np.zeros((3, HEIGHT, WIDTH), np.uint8)
    conf = np.full((3, HEIGHT, WIDTH), 250, np.uint8)
    for i in range(3):
        cv2.imwrite(str(tmp_path / "test" / f"{ids[i]}.jpg"), strip(rng))
        label[i, 30:70, 50 + 100 * i : 150 + 100 * i] = (
            i + 1
        )  # pseudo defect, asymmetric in x
        label[i, 90:110, 600:700] = 255  # ignored region from the pair filter
        conf[i, 0:10, :] = 100  # low-confidence band
    np.savez_compressed(
        tmp_path / "pseudo.npz", image_ids=np.array(ids), label=label, conf=conf
    )
    return tmp_path, records, label, conf


def config(root, **kw):
    base = dict(
        data_root=str(root),
        output_dir=str(root / "out"),
        device="cpu",
        encoder="resnet18",
        decoder="Unet",
        encoder_weights="none",
        head="softmax",
        batch_size=2,
        workers=0,
        amp=False,
        augmentation=dict(hflip=0.5, vflip=0.5, gamma=0.2, contrast=0.2, noise=0.1),
        pos_weight=[2.0, 2.0, 1.5, 1.5],
    )
    base.update(kw)
    return Config(**base).validate()


def test_validation_and_defaults(fake):
    root = fake[0]
    assert not Config().pseudo_enabled and Config().pseudo_labels == ""
    with pytest.raises(ValueError):
        config(root, pseudo_fraction=0.3)
    with pytest.raises(ValueError):
        config(root, pseudo_labels="pseudo.npz", pseudo_fraction=0.95)
    with pytest.raises(ValueError):
        config(root, pseudo_labels="pseudo.npz", pseudo_fraction=0.3, pseudo_weight=0)
    with pytest.raises(ValueError):
        config(
            root, pseudo_labels="pseudo.npz", pseudo_fraction=0.3, specialist_class=1
        )


def test_confidence_threshold_and_mask(fake):
    root, records, label, conf = fake
    cfg = config(
        root, pseudo_labels="pseudo.npz", pseudo_fraction=0.5, pseudo_confidence=0.5
    )
    p = PseudoLabels(cfg, root / "cache")
    mask = p.mask(1)
    ignored = (mask < 0).all(0)
    assert ((mask < 0).any(0) == ignored).all()
    assert (ignored == ((label[1] == 255) | (conf[1] < 128))).all()
    assert (mask[1][~ignored] == (label[1] == 2)[~ignored]).all() and (
        mask[1] > 0
    ).sum() == 40 * 100


def test_flip_moves_pseudo_label_with_image(fake):
    root, records, label, conf = fake
    cfg = config(
        root,
        pseudo_labels="pseudo.npz",
        pseudo_fraction=0.5,
        augmentation=dict(hflip=1.0),
    )
    ds = training_dataset(cfg, records)
    item = ds[len(records) + 2]
    assert (
        item["image_id"] == "TEST2"
        and bool(item["pseudo"])
        and float(item["sample_weight"]) == 1.0
    )
    expected = label[2][:, ::-1]
    assert torch.equal(item["mask"][2] > 0, torch.from_numpy((expected == 3).copy()))
    assert torch.equal(
        (item["mask"] < 0).all(0), torch.from_numpy((expected == 255).copy())
    )
    raw = cv2.imread(str(root / "test/TEST2.jpg"), cv2.IMREAD_GRAYSCALE)[
        :, ::-1
    ].astype(np.float32)
    assert torch.allclose(
        item["image"][0], torch.from_numpy((raw - raw.mean()) / raw.std()), atol=1e-4
    )


def test_sampler_mix_keeps_labelled_stream():
    base = torch.utils.data.RandomSampler(
        range(6), generator=torch.Generator().manual_seed(3)
    )
    reference = list(
        torch.utils.data.RandomSampler(
            range(6), generator=torch.Generator().manual_seed(3)
        )
    )
    sampler = PseudoMixSampler(base, 6, 3, 0.5, seed=1)
    out = list(sampler)
    assert len(out) == len(sampler) == 12
    assert [i for i in out if i < 6] == reference
    assert sorted(i for i in out if i >= 6) == [
        6,
        6,
        7,
        7,
        8,
        8,
    ]  # uniform: each pseudo strip once per pass


@pytest.mark.parametrize(
    "head,overlap,presence",
    [
        ("softmax", "dice", 0.0),
        ("softmax", "dice", 0.2),
        ("softmax", "lovasz_softmax", 0.0),
        ("sigmoid", "dice", 0.2),
    ],
)
def test_masked_loss_equals_original_without_ignore(fake, head, overlap, presence):
    cfg = config(fake[0], head=head, overlap_loss=overlap, presence_weight=presence)
    criterion = SegmentationLoss(cfg)
    torch.manual_seed(0)
    logits = torch.randn(3, 5 if head == "softmax" else 4, 32, 48)
    y = torch.zeros(3, 4, 32, 48)
    y[0, 1, 4:12, 5:20] = 1
    y[2, 3, 10:30, 20:40] = 1
    reference, ref_parts = criterion(logits, y)
    masked, parts = criterion(logits, y, sample_weight=torch.ones(3))
    assert torch.allclose(reference, masked, rtol=1e-6, atol=1e-7)
    assert all(
        torch.allclose(ref_parts[k], parts[k], rtol=1e-6, atol=1e-7) for k in ref_parts
    )
    doubled, _ = criterion(logits, y, sample_weight=torch.full((3,), 2.0))
    assert torch.allclose(doubled, 2 * reference, rtol=1e-5)


@pytest.mark.parametrize(
    "head,overlap,presence",
    [
        ("softmax", "dice", 0.2),
        ("softmax", "lovasz_softmax", 0.0),
        ("sigmoid", "dice", 0.2),
    ],
)
def test_ignored_pixels_have_zero_gradient(fake, head, overlap, presence):
    """(a) One CPU forward/backward of a resnet18 Unet on a mixed labelled+pseudo batch."""
    root, records, label, conf = fake
    cfg = config(
        root,
        head=head,
        overlap_loss=overlap,
        presence_weight=presence,
        pseudo_labels="pseudo.npz",
        pseudo_fraction=0.5,
        pseudo_confidence=0.5,
        pseudo_weight=0.5,
    )
    seed_everything(0)
    ds = training_dataset(cfg, records)
    batch = torch.utils.data.default_collate(
        [ds[0], ds[len(records)], ds[len(records) + 1]]
    )
    assert batch["pseudo"].tolist() == [False, True, True] and batch[
        "sample_weight"
    ].tolist() == [1.0, 0.5, 0.5]
    model = build_model(cfg, pretrained=False).train()
    logits = model(batch["image"])
    logits.retain_grad()
    loss, parts = SegmentationLoss(cfg)(
        logits, batch["mask"], sample_weight=batch["sample_weight"]
    )
    loss.backward()
    ignored = (batch["mask"] < 0).all(1)
    assert ignored[1:].any() and not ignored[0].any()
    grad = logits.grad.abs().sum(1)
    assert (
        torch.isfinite(loss) and grad[ignored].max() == 0 and grad[~ignored].max() > 0
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    # Changing logits at ignored pixels leaves the loss unchanged.
    with torch.no_grad():
        moved = logits.detach().clone()
        moved[ignored[:, None].expand_as(moved)] += 5.0
        again, _ = SegmentationLoss(cfg)(
            moved, batch["mask"], sample_weight=batch["sample_weight"]
        )
    assert torch.allclose(again, loss.detach())


def run_epoch(cfg, records):
    """Two batches of real train_epoch on CPU; returns batches seen, logs, and final weights."""
    seed_everything(cfg.seed)
    ds = training_dataset(cfg, records)
    loader = make_loader(ds, cfg, training=True)
    batches = [
        dict(image=b["image"].clone(), mask=b["mask"].clone(), ids=list(b["image_id"]))
        for b in loader
    ]
    seed_everything(cfg.seed)
    ds = training_dataset(cfg, records)
    loader = make_loader(ds, cfg, training=True)
    torch.manual_seed(1)
    model = build_model(cfg, pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    logs = train_epoch(
        model,
        loader,
        SegmentationLoss(cfg),
        optimizer,
        scaler,
        torch.device("cpu"),
        cfg,
    )
    return batches, logs, model.state_dict()


@pytest.mark.parametrize("sampling", ["natural", "rare_sqrt"])
def test_pseudo_fraction_zero_is_identical(fake, sampling):
    """(b) pseudo_labels set but pseudo_fraction=0 -> identical batches, losses and weights."""
    root, records = fake[0], fake[1]
    off_batches, off_logs, off_state = run_epoch(
        config(root, sampling=sampling), records
    )
    zero_batches, zero_logs, zero_state = run_epoch(
        config(
            root, sampling=sampling, pseudo_labels="pseudo.npz", pseudo_fraction=0.0
        ),
        records,
    )
    assert len(off_batches) == len(zero_batches) == 2
    for a, b in zip(off_batches, zero_batches):
        assert (
            a["ids"] == b["ids"]
            and torch.equal(a["image"], b["image"])
            and torch.equal(a["mask"], b["mask"])
        )
    timing = ("train/seconds", "train/samples_per_sec")
    assert {k: v for k, v in off_logs.items() if k not in timing} == {
        k: v for k, v in zero_logs.items() if k not in timing
    }
    assert all(torch.equal(off_state[k], zero_state[k]) for k in off_state)
    assert not (root / "out" / "pseudo_cache").exists()


def test_pseudo_epoch_runs(fake):
    root, records = fake[0], fake[1]
    batches, logs, _ = run_epoch(
        config(
            root,
            pseudo_labels="pseudo.npz",
            pseudo_fraction=0.5,
            pseudo_confidence=0.5,
            pseudo_weight=0.5,
        ),
        records,
    )
    ids = [i for b in batches for i in b["ids"]]
    assert len(ids) == 8 and sum(i.startswith("TEST") for i in ids) == 4
    assert (
        logs["train/exposure_pseudo_fraction"] == 0.5
        and logs["train/exposure_ignored_pixel_fraction"] > 0
    )
    assert np.isfinite(logs["train/loss_total"])


def test_train_fold_with_pseudo_logs_metadata(fake, monkeypatch):
    """Full train_fold incl. RunLogger: cfg.pseudo_labels (path) and the pseudo metadata must not collide.
    Regression: the old metadata key 'pseudo_labels' raised a rank-0-only TypeError that hung DDP."""
    import json
    import src.training.loop as loop

    root, records = fake[0], [dict(r, fold=i % 2) for i, r in enumerate(fake[1])]
    monkeypatch.setattr(loop, "run_metadata", lambda *a, **kw: {"dataset_hashes": {}})
    (root / "folds.csv").write_text("image_id,fold,label_combo\n")
    cfg = config(
        root,
        epochs=1,
        wandb_mode="disabled",
        calibrate_after_training=False,
        folds_path=str(root / "folds.csv"),
        pseudo_labels="pseudo.npz",
        pseudo_fraction=0.5,
        pseudo_confidence=0.5,
        pseudo_weight=0.5,
    )
    summary = loop.train_fold(cfg, 0, records)
    assert summary["val_count"] == 2
    logged = json.loads((root / "out" / "fold0" / "config.json").read_text())
    assert (
        logged["pseudo_labels"] == "pseudo.npz"
        and logged["pseudo_label_data"]["images"] == 3
    )


def _two_rank_cache_worker(rank, init_file, root):
    import torch.distributed as dist
    from pathlib import Path

    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2
    )
    try:
        cfg = config(
            Path(root),
            pseudo_labels="pseudo.npz",
            pseudo_fraction=0.5,
            pseudo_confidence=0.5,
        )
        p = PseudoLabels(cfg, Path(root) / "cache")
        assert p.path.exists() and p.mask(0).shape == (4, HEIGHT, WIDTH)
        assert not list((Path(root) / "cache").glob("*.tmp.npy"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo unavailable"
)
def test_two_rank_cache_built_once_by_rank0(fake, tmp_path_factory):
    """Under DDP only rank 0 decompresses/publishes the memmap cache; the barrier orders the other rank's open."""
    import torch.multiprocessing as mp

    init = tmp_path_factory.mktemp("init") / "file"
    mp.spawn(
        _two_rank_cache_worker, args=(str(init), str(fake[0])), nprocs=2, join=True
    )


def test_ddp_timeout_config(monkeypatch):
    from datetime import timedelta
    import src.training.distributed as distributed

    assert Config().ddp_timeout_minutes == 30
    with pytest.raises(ValueError):
        Config(ddp_timeout_minutes=0).validate()
    seen = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(distributed, "distributed_active", lambda: False)
    monkeypatch.setattr(
        distributed.dist, "init_process_group", lambda **kw: seen.update(kw)
    )
    cfg = Config(
        device="cpu", parallel_backend="ddp", batch_size=4, ddp_timeout_minutes=7
    ).validate()
    assert distributed.initialize_distributed(cfg) and seen == dict(
        backend="gloo", timeout=timedelta(minutes=7)
    )
