import numpy as np
import pytest
import torch
from src.config import Config
from src.data.transforms import normalize_image
from src.models.segmentation import build_model, probabilities
from src.losses.segmentation import SegmentationLoss


@pytest.mark.parametrize("head,channels", [("sigmoid", 4), ("softmax", 5)])
def test_native_forward_backward(head, channels):
    torch.set_num_threads(2)
    cfg = Config(head=head, encoder_weights="none")
    model = build_model(cfg, pretrained=False)
    x = torch.randn(1, 1, 128, 800)
    y = torch.zeros(1, 4, 128, 800)
    y[0, 1, 20:100, 100:105] = 1
    logits = model(x)
    assert logits.shape == (1, channels, 128, 800)
    assert probabilities(logits, head).shape == y.shape
    loss, _ = SegmentationLoss(cfg)(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.segmentation_head[0].weight.grad is not None


def test_normalisation_shift_invariant_and_constant_safe():
    image = np.tile(np.arange(128, dtype=np.uint8)[:, None], (1, 800))
    cfg = Config()
    np.testing.assert_allclose(
        normalize_image(image, cfg), normalize_image(image + 20, cfg), atol=1e-6
    )
    assert not normalize_image(np.full((128, 800), 50, np.uint8), cfg).any()
