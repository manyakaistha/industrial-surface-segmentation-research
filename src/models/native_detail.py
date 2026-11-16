"""Supervised native-pixel residual refinement with a frozen semantic parent.

The Haar and space-to-depth variants have identical trainable architecture and
parameter counts. Only the fixed basis of the four grayscale detail channels
differs. Neither variant uses teacher masks as labels.
"""
import torch
from torch import nn
from torch.nn import functional as F


def detail_bands(images, basis):
    """Return four aligned half-resolution channels from one grayscale channel."""
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError('native detail expects N,1,H,W grayscale images')
    if images.shape[-2] % 2 or images.shape[-1] % 2:
        raise ValueError('native detail requires even image dimensions')
    pixels = F.pixel_unshuffle(images, 2)
    if basis == 'spatial':
        return pixels
    if basis != 'haar':
        raise ValueError('detail basis must be haar or spatial')
    a, b, c, d = pixels.chunk(4, dim=1)
    return torch.cat(((a+b+c+d)/2, (a-b+c-d)/2,
                      (a+b-c-d)/2, (a-b-c+d)/2), dim=1)


class NativeDetailRefiner(nn.Module):
    """Preserve a 2x SMP parent's semantics and learn a native-image logit residual.

    ``parent`` must be NativeResolutionModel(SMP Segformer, scale=2). The parent
    is frozen, evaluated without gradients, and remains in eval mode when the
    refiner is trained. Soft contextual gates never exclude predicted background.
    The last projection starts at zero, giving exact parent-output parity.
    """
    def __init__(self, parent, basis='haar', width=32):
        super().__init__()
        if basis not in ('haar', 'spatial'):
            raise ValueError('detail basis must be haar or spatial')
        if not isinstance(width, int) or width < 4:
            raise ValueError('detail width must be an integer >=4')
        if getattr(parent, 'scale', None) != 2 or not hasattr(parent, 'model'):
            raise ValueError('native detail requires a scale-2 NativeResolutionModel parent')
        channels = parent.model.encoder.out_channels
        self.feature_index = next(i for i,c in enumerate(channels) if i > 0 and c > 0)
        self.parent = parent.requires_grad_(False).eval()
        self.basis, self.width = basis, width
        self.semantic_projection = nn.Sequential(nn.Conv2d(channels[self.feature_index], width, 1), nn.GELU())
        self.detail_projection = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.GELU())
        self.semantic_gate = nn.Conv2d(width+5, width, 1)
        self.mix = nn.Sequential(nn.Conv2d(2*width+5, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.output_projection = nn.Conv2d(width, 5*4, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def parent_outputs(self, images):
        """Replicate parent's forward exactly while retaining its finest feature."""
        self.parent.eval()
        with torch.no_grad():
            enlarged = F.interpolate(images, scale_factor=self.parent.scale, mode='bilinear', align_corners=False)
            features = self.parent.model.encoder(enlarged)
            decoded = self.parent.model.decoder(features)
            logits = self.parent.model.segmentation_head(decoded)
            coarse = F.interpolate(logits, size=images.shape[-2:], mode='bilinear', align_corners=False)
            finest = features[self.feature_index]
        return coarse, finest

    def forward(self, images):
        bands = detail_bands(images, self.basis)
        coarse, finest = self.parent_outputs(images)
        if coarse.shape[1] != 5:
            raise ValueError('native detail requires a five-logit softmax parent')
        size = bands.shape[-2:]
        semantic = self.semantic_projection(F.interpolate(finest, size=size, mode='bilinear', align_corners=False))
        coarse_half = F.interpolate(coarse, size=size, mode='bilinear', align_corners=False)
        gate = torch.sigmoid(self.semantic_gate(torch.cat((semantic, coarse_half), dim=1)))
        detail = self.detail_projection(bands) * gate
        refined = self.mix(torch.cat((detail, semantic, coarse_half), dim=1))
        residual = F.pixel_shuffle(self.output_projection(refined), 2)
        return coarse + residual
