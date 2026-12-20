"""End-to-end subprocess CLI checks and validation tests for distillation, training, and inference."""

import json
import os
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from src.config import Config, CLASSES, HEIGHT, WIDTH
from src.distill import build_soft_teacher
from src.models.segmentation import build_model

CODE_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args, check=True):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE_ROOT)
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


@pytest.mark.parametrize("module", ["src.train", "src.distill", "src.predict"])
def test_cli_help_entrypoints(module):
    res = _run_cli([module, "--help"])
    assert res.returncode == 0
    assert "usage:" in res.stdout.lower()


def test_distill_cli_roundtrip_and_sanitized_metadata(tmp_path):
    probs = np.zeros((2, 4, HEIGHT, WIDTH), dtype=np.float32)
    probs[0, 0, 20:50, 100:180] = 0.9
    probs[1, 2, 30:70, 200:300] = 0.85
    np.save(tmp_path / "teacher_a.npy", probs)
    np.savez_compressed(
        tmp_path / "teacher_b.npz",
        image_ids=np.array(["T0", "T1"]),
        probs=(probs * 0.8).astype(np.float16),
    )
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(["T0", "T1"]))
    out_npz = tmp_path / "soft.npz"

    res = _run_cli(
        [
            "src.distill",
            "--probs",
            str(tmp_path / "teacher_a.npy"),
            str(tmp_path / "teacher_b.npz"),
            "--weights",
            "0.6",
            "0.4",
            "--image-ids",
            str(ids_path),
            "--output",
            str(out_npz),
        ]
    )
    meta = json.loads(res.stdout)
    assert meta["images"] == 2
    assert [s["name"] for s in meta["sources"]] == ["teacher_a.npy", "teacher_b.npz"]
    assert all(len(s["sha256"]) == 64 for s in meta["sources"])
    assert str(tmp_path) not in json.dumps(meta)
    assert out_npz.exists() and out_npz.with_suffix(".json").exists()
    with np.load(out_npz, allow_pickle=False) as z:
        assert z["probs_u8"].shape == (2, 4, HEIGHT, WIDTH)
        assert z["probs_u8"].dtype == np.uint8
        assert int(z["probs_u8"].astype(np.uint16).sum(1).max()) <= 255


def test_distill_validation_rejects_mismatched_ids_bad_weights_and_bad_probs(tmp_path):
    p = np.zeros((2, 4, HEIGHT, WIDTH), dtype=np.float32)
    np.savez_compressed(
        tmp_path / "a.npz", image_ids=np.array(["A", "B"]), probs=p.astype(np.float16)
    )
    np.savez_compressed(
        tmp_path / "b.npz", image_ids=np.array(["B", "A"]), probs=p.astype(np.float16)
    )
    np.save(tmp_path / "c.npy", p)

    # Mismatched embedded IDs across .npz inputs
    with pytest.raises(ValueError, match="image_ids mismatch"):
        build_soft_teacher(
            [tmp_path / "a.npz", tmp_path / "b.npz"], tmp_path / "out.npz"
        )

    # Explicit --image-ids mismatch against embedded .npz IDs (even when mixed with .npy first!)
    bad_ids = tmp_path / "bad_ids.json"
    bad_ids.write_text(json.dumps(["X", "Y"]))
    with pytest.raises(ValueError, match="image_ids mismatch"):
        build_soft_teacher(
            [tmp_path / "c.npy", tmp_path / "a.npz"],
            tmp_path / "out.npz",
            image_ids=bad_ids,
        )

    # Duplicate IDs
    dup_ids = tmp_path / "dup_ids.json"
    dup_ids.write_text(json.dumps(["A", "A"]))
    with pytest.raises(ValueError, match="Duplicate"):
        build_soft_teacher(
            [tmp_path / "c.npy"], tmp_path / "out.npz", image_ids=dup_ids
        )

    # Negative / non-finite weights
    with pytest.raises(ValueError, match="non-negative"):
        build_soft_teacher(
            [tmp_path / "a.npz", tmp_path / "c.npy"],
            tmp_path / "out.npz",
            weights=[1.5, -0.5],
        )
    with pytest.raises(ValueError, match="non-negative"):
        build_soft_teacher(
            [tmp_path / "a.npz"], tmp_path / "out.npz", weights=[float("nan")]
        )

    # Out-of-range or NaN probabilities
    bad_p = p.copy()
    bad_p[0, 0, 0, 0] = 1.2
    np.save(tmp_path / "bad_range.npy", bad_p)
    good_ids = tmp_path / "good_ids.json"
    good_ids.write_text(json.dumps(["A", "B"]))
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        build_soft_teacher(
            [tmp_path / "bad_range.npy"], tmp_path / "out.npz", image_ids=good_ids
        )

    nan_p = p.copy()
    nan_p[1, 0, 0, 0] = float("nan")
    np.save(tmp_path / "bad_nan.npy", nan_p)
    with pytest.raises(ValueError, match="finite"):
        build_soft_teacher(
            [tmp_path / "bad_nan.npy"], tmp_path / "out.npz", image_ids=good_ids
        )


def test_single_image_predict_cli(tmp_path):
    cfg = Config(
        encoder="resnet18",
        decoder="Unet",
        encoder_weights="none",
        head="softmax",
        device="cpu",
    ).validate()
    model = build_model(cfg, pretrained=False).eval()
    ckpt_path = tmp_path / "best_model.pt"
    torch.save(
        dict(model=model.state_dict(), config=cfg.snapshot(), fold=0, epoch=0),
        ckpt_path,
    )

    img = np.full((HEIGHT, WIDTH), 120, dtype=np.uint8)
    img[30:60, 150:220] = 220
    img_path = tmp_path / "strip.jpg"
    cv2.imwrite(str(img_path), img)
    out_json = tmp_path / "pred.json"

    res = _run_cli(
        [
            "src.predict",
            "--checkpoint",
            str(ckpt_path),
            "--image",
            str(img_path),
            "--device",
            "cpu",
            "--defaults",
            "--output",
            str(out_json),
        ]
    )
    payload = json.loads(res.stdout)
    assert out_json.exists()
    assert payload["head"] == "softmax"
    assert set(payload["predictions"]) == set(CLASSES)
    for cls in CLASSES:
        assert isinstance(payload["predictions"][cls]["pixels"], int)
        assert isinstance(payload["predictions"][cls]["rle"], str)
