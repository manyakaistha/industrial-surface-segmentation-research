import numpy as np
import pytest
from src.data.rle import rle_decode, rle_encode


@pytest.mark.parametrize("kind", ["empty", "full", "edges", "random"])
def test_roundtrip(kind):
    mask = np.zeros((128, 800), np.uint8)
    if kind == "full":
        mask[:] = 1
    elif kind == "edges":
        mask[0, 0] = mask[-1, -1] = 1
    elif kind == "random":
        mask = (np.random.default_rng(42).random(mask.shape) < 0.02).astype(np.uint8)
    np.testing.assert_array_equal(rle_decode(rle_encode(mask), clamp=False), mask)


def test_fortran_and_clamp():
    mask = rle_decode("2 2 102400 2")
    assert mask[1, 0] == mask[2, 0] == mask[-1, -1] == 1
    assert mask.sum() == 3
    with pytest.raises(ValueError):
        rle_decode("102400 2", clamp=False)


@pytest.mark.parametrize("rle", ["0 1", "1 -1", "102401 1", "1", "1 3 2 1"])
def test_bad_rle(rle):
    with pytest.raises(ValueError):
        rle_decode(rle)
