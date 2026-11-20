import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

def contiguous_mps_features(module, args, features):
    # ConvNeXt and CAFormer return strided feature tensors. Local PyTorch 2.8 MPS
    # BatchNorm backward in the decoder rejects that layout. Copy only on MPS;
    # preserve values/state keys and leave CUDA's faster layout untouched.
    if features and features[0].device.type == 'mps':
        return [feature.contiguous() for feature in features]
    return features

def patch_mps_adaptive_pool(model):
    # PyTorch MPS rejects AdaptiveAvgPool2d when spatial dims aren't divisible by output_size (e.g. UPerNet PSP 8x50 -> 3,6).
    # Zero effect on CUDA/CPU; preserves exact state_dict keys.
    for mod in model.modules():
        if isinstance(mod, torch.nn.AdaptiveAvgPool2d):
            orig_forward = mod.forward
            def _mps_safe_forward(x, _orig=orig_forward, _out=mod.output_size):
                if x.device.type == 'mps':
                    oh, ow = (_out, _out) if isinstance(_out, int) else _out
                    if (oh is not None and x.shape[-2] % oh != 0) or (ow is not None and x.shape[-1] % ow != 0):
                        return _orig(x.cpu()).to(x.device)
                return _orig(x)
            mod.forward = _mps_safe_forward
    return model

class NativeResolutionModel(torch.nn.Module):
    """Isotropic image upsampling inside the model; loss and predictions stay native.

    Masks are never interpolated. Downsample logits before sigmoid/softmax, identically
    in train, validation and inference; the wrapper is persisted in checkpoint config.
    """
    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, images):
        shape = images.shape[-2:]
        enlarged = F.interpolate(images, scale_factor=self.scale, mode='bilinear', align_corners=False)
        logits = self.model(enlarged)
        return F.interpolate(logits, size=shape, mode='bilinear', align_corners=False)

def build_model(cfg, pretrained=True):
    if cfg.decoder == 'DetailSegformer':
        from dataclasses import replace
        from .native_detail import NativeDetailRefiner
        parent = build_model(replace(cfg, decoder='Segformer', init_checkpoint_mode='full'), pretrained)
        return NativeDetailRefiner(parent, basis=cfg.detail_basis, width=cfg.detail_width)
    if cfg.decoder == 'WaveletSegformer':
        from .wavelet_adapter import WaveletDecoder
        model = smp.Segformer(encoder_name=cfg.encoder,
                              encoder_weights=cfg.encoder_weights if pretrained and cfg.encoder_weights != 'none' else None,
                              in_channels=1, classes=4 if cfg.head == 'sigmoid' else 5)
        index = next(i for i, channels in enumerate(model.encoder.out_channels) if i > 0 and channels > 0)
        model.decoder = WaveletDecoder(model.decoder, model.encoder.out_channels[index], index)
        return model if cfg.input_scale == 1 else NativeResolutionModel(model, cfg.input_scale)
    if cfg.decoder in ('FreqSegformer','FreqControl','WPFormer'):
        if cfg.head!='softmax' or (cfg.input_scale!=1 and cfg.decoder!='WPFormer'):
            raise ValueError('Frequency pilot requires native generalist softmax (WPFormer may use input_scale 2)')
        from .frequency import build_frequency_model
        model=build_frequency_model(cfg,pretrained)
        return model if cfg.input_scale==1 else NativeResolutionModel(model,cfg.input_scale)
    kwargs = dict(encoder_name=cfg.encoder, encoder_weights=cfg.encoder_weights if pretrained and cfg.encoder_weights != 'none' else None, in_channels=1, classes=4 if cfg.head == 'sigmoid' else 5, activation=None)
    if cfg.decoder in ('Unet', 'UnetPlusPlus'):
        kwargs['decoder_channels'] = tuple(cfg.decoder_channels)
        kwargs['decoder_attention_type'] = cfg.decoder_attention or None
    if cfg.decoder == 'DeepLabV3Plus':
        kwargs.update(encoder_output_stride=cfg.encoder_output_stride, decoder_atrous_rates=tuple(cfg.decoder_atrous_rates))
    if cfg.decoder not in ('Unet', 'UnetPlusPlus', 'FPN', 'DeepLabV3Plus', 'Segformer', 'UPerNet'):
        raise ValueError('unsupported decoder')
    model = getattr(smp, cfg.decoder)(**kwargs)
    if cfg.encoder.startswith(('tu-convnext', 'tu-caformer', 'tu-eva', 'tu-swin', 'tu-pvt')):
        model.encoder.register_forward_hook(contiguous_mps_features)
    if cfg.decoder == 'UPerNet':
        patch_mps_adaptive_pool(model)
    if cfg.parallel_backend == 'ddp' and cfg.encoder.startswith('efficientnet-'):
        # SMP's classic EfficientNet encoder retains classification-only head
        # modules but forward() stops at feature blocks. Freeze these unused
        # parameters so DDP has no missing-gradient reductions; keep state keys.
        for name in ('_conv_head', '_bn1'):
            module=getattr(model.encoder,name,None)
            if module is not None:
                module.requires_grad_(False)
    if cfg.parallel_backend == 'ddp' and cfg.decoder_attention:
        # SMP constructs attention1 on the final decoder block but calls it only
        # when a skip exists. The final full-resolution block has no skip. Keep
        # its state keys while freezing this unreachable branch for DDP.
        if cfg.decoder == 'UnetPlusPlus':
            model.decoder.blocks[f'x_0_{model.decoder.depth}'].attention1.requires_grad_(False)
        elif cfg.decoder == 'Unet':
            model.decoder.blocks[-1].attention1.requires_grad_(False)
    return model if cfg.input_scale == 1 else NativeResolutionModel(model, cfg.input_scale)

def probabilities(logits, head):
    return logits.sigmoid() if head == 'sigmoid' else logits.softmax(dim=1)[:, 1:]
