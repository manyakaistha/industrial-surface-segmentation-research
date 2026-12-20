import numpy as np
from src.metrics.segmentation import image_scores, summarize_scores, postprocess


def test_empty_step_function():
    target = np.zeros((2, 4, 128, 800), bool)
    pred = target.copy()
    pred[0, 1, 0, 0] = True
    scores = image_scores(pred, target)
    assert scores["dice"][0, 1] == 0
    assert scores["dice"][1, 1] == 1
    metrics = summarize_scores(scores)
    assert metrics["dice_mean"] == 7 / 8
    assert metrics["fp_rate_on_empty_b"] == 0.5
    assert metrics["clean_image_perfect_rate"] == 0.5


def test_image_average_not_global_dice():
    y = np.zeros((2, 4, 3, 3), bool)
    p = y.copy()
    y[0, 0, :2, :2] = True
    p[0, 0, 0, 0] = True
    assert image_scores(p, y)["dice"][:, 0].mean() == 0.7


def test_exclusivity_and_component_area():
    probs = np.zeros((4, 4, 5), np.float32)
    probs[0, :2, :2] = 0.7
    probs[1, :2, :2] = 0.8
    masks = postprocess(probs, [0.5, 0.9, 0.5, 0.5], [4, 0, 0, 0])
    assert masks[0].sum() == 4 and masks[1].sum() == 0
    assert masks.sum(0).max() == 1
    assert not postprocess(probs, [0.5] * 4, [0, 5, 0, 0]).any()


def test_softmax_background_wins():
    probs = np.full((4, 2, 2), 0.1, np.float32)
    assert not postprocess(probs, [0.05] * 4, [0] * 4, "softmax").any()
