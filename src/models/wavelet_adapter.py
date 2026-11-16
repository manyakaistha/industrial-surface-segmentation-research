"""Spatially aligned Haar residual refinement for a standard SegFormer decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def haar_split(x):
    """Orthonormal LL/LH/HL/HH bands; replicate-pad odd edges, never reshape geometry."""
    x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode='replicate')
    a, b, c, d = x[..., ::2, ::2], x[..., ::2, 1::2], x[..., 1::2, ::2], x[..., 1::2, 1::2]
    return torch.cat(((a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2), 1)


def haar_merge(bands, shape):
    ll, lh, hl, hh = bands.chunk(4, dim=1)
    # pixel_shuffle expects four spatial offsets per channel, not four channel blocks.
    pixels = torch.stack(((ll+lh+hl+hh)/2, (ll-lh+hl-hh)/2,
                          (ll+lh-hl-hh)/2, (ll-lh-hl+hh)/2), dim=2)
    x = F.pixel_shuffle(pixels.flatten(1, 2), 2)
    return x[..., :shape[-2], :shape[-1]]


class WaveletDecoder(nn.Module):
    """Refine finest encoder features with local directional bands, then decode normally.

    Zero band gains make the initial model exactly equal to its spatial baseline.
    This is a small custom Haar adapter, not the published WPFormer or WTConv.
    """
    def __init__(self, decoder, channels, feature_index):
        super().__init__()
        self.spatial = decoder
        self.feature_index = feature_index
        self.band_filter = nn.Conv2d(4*channels, 4*channels, 3, padding=1, groups=4*channels, bias=False)
        self.band_gain = nn.Parameter(torch.zeros(1, 4*channels, 1, 1))

    def forward(self, features):
        features = list(features)
        x = features[self.feature_index]
        bands = haar_split(x)
        residual = self.band_filter(bands) * self.band_gain
        features[self.feature_index] = x + haar_merge(residual, x.shape)
        return self.spatial(features)
