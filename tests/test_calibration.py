import numpy as np
import pytest
import json
from src.predict import read_checkpoint_calibration
from src.utils.logging import sha256_file
from src.metrics.segmentation import dice_for_area_maps, evaluate_probabilities


@pytest.mark.parametrize("head", ["sigmoid", "softmax"])
def test_component_reuse_matches_full_evaluation(head):
    rng = np.random.default_rng(42)
    p = rng.random((3, 4, 6, 10), dtype=np.float32)
    if head == "softmax":
        p = p / (p.sum(axis=1, keepdims=True) + 1)
    y = rng.random(p.shape) > 0.92
    y[0] = False
    maps = [[0, 0, 0, 0], [3, 0, 4, 2], [0, 8, 0, 0]]
    thresholds = [0.3, 0.4, 0.5, 0.6]
    scores = dice_for_area_maps(p, y, thresholds, maps, head)
    brute = [
        evaluate_probabilities(p, y, thresholds, m, head)[0]["dice_mean"] for m in maps
    ]
    np.testing.assert_allclose(scores, brute, atol=1e-15)


def test_parallel_calibration_preserves_image_weights():
    rng = np.random.default_rng(123)
    p = rng.random((67, 4, 6, 10), dtype=np.float32)
    y = rng.random(p.shape) > 0.9
    y[:10] = False
    maps = [[0] * 4, [3, 0, 4, 5]]
    single = dice_for_area_maps(p, y, [0.5] * 4, maps, "sigmoid")
    parallel = dice_for_area_maps(p, y, [0.5] * 4, maps, "sigmoid", workers=4)
    np.testing.assert_allclose(single, parallel, atol=1e-15)


def test_stale_checkpoint_calibration_rejected(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint version 1")
    settings = {"checkpoint_sha256": sha256_file(checkpoint), "thresholds": [0.5] * 4}
    (tmp_path / "calibration.json").write_text(json.dumps(settings))
    assert read_checkpoint_calibration(checkpoint)["thresholds"] == [0.5] * 4
    checkpoint.write_bytes(b"checkpoint version 2")
    with pytest.raises(ValueError, match="does not match checkpoint"):
        read_checkpoint_calibration(checkpoint)
