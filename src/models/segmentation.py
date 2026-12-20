import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def contiguous_mps_features(module, args, features):
    # Copy strided backbone features on MPS so decoder BatchNorm backward succeeds; CUDA untouched.
    if features and features[0].device.type == "mps":
        return [feature.contiguous() for feature in features]
    return features


def patch_mps_adaptive_pool(model):
    # PyTorch MPS rejects AdaptiveAvgPool2d when spatial dims aren't divisible by output_size.
    for mod in model.modules():
        if isinstance(mod, torch.nn.AdaptiveAvgPool2d):
            orig_forward = mod.forward

            def _mps_safe_forward(x, _orig=orig_forward, _out=mod.output_size):
                if x.device.type == "mps":
                    oh, ow = (_out, _out) if isinstance(_out, int) else _out
                    if (oh is not None and x.shape[-2] % oh != 0) or (
                        ow is not None and x.shape[-1] % ow != 0
                    ):
                        return _orig(x.cpu()).to(x.device)
                return _orig(x)

            mod.forward = _mps_safe_forward
    return model


class NativeResolutionModel(torch.nn.Module):
    """Isotropic image upsampling inside the model; loss and predictions stay native."""

    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, images):
        shape = images.shape[-2:]
        enlarged = F.interpolate(
            images, scale_factor=self.scale, mode="bilinear", align_corners=False
        )
        logits = self.model(enlarged)
        return F.interpolate(logits, size=shape, mode="bilinear", align_corners=False)


def build_model(cfg, pretrained=True):
    kwargs = dict(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights
        if pretrained and cfg.encoder_weights != "none"
        else None,
        in_channels=1,
        classes=4 if cfg.head == "sigmoid" else 5,
        activation=None,
    )
    if cfg.decoder in ("Unet", "UnetPlusPlus"):
        kwargs["decoder_channels"] = tuple(cfg.decoder_channels)
        kwargs["decoder_attention_type"] = cfg.decoder_attention or None
    if cfg.decoder == "DeepLabV3Plus":
        kwargs.update(
            encoder_output_stride=cfg.encoder_output_stride,
            decoder_atrous_rates=tuple(cfg.decoder_atrous_rates),
        )
    if cfg.decoder not in (
        "Unet",
        "UnetPlusPlus",
        "FPN",
        "DeepLabV3Plus",
        "Segformer",
        "UPerNet",
    ):
        raise ValueError("unsupported decoder")
    model = getattr(smp, cfg.decoder)(**kwargs)
    if cfg.encoder.startswith(
        (
            "tu-convnext",
            "tu-caformer",
            "tu-eva",
            "tu-swin",
            "tu-pvt",
            "tu-hrnet",
            "tu-mambaout",
        )
    ):
        model.encoder.register_forward_hook(contiguous_mps_features)
    if cfg.decoder == "UPerNet":
        patch_mps_adaptive_pool(model)
    if cfg.parallel_backend == "ddp" and cfg.encoder.startswith("efficientnet-"):
        for name in ("_conv_head", "_bn1"):
            module = getattr(model.encoder, name, None)
            if module is not None:
                module.requires_grad_(False)
    if cfg.parallel_backend == "ddp" and cfg.decoder_attention:
        if cfg.decoder == "UnetPlusPlus":
            model.decoder.blocks[
                f"x_0_{model.decoder.depth}"
            ].attention1.requires_grad_(False)
        elif cfg.decoder == "Unet":
            model.decoder.blocks[-1].attention1.requires_grad_(False)
    return (
        model if cfg.input_scale == 1 else NativeResolutionModel(model, cfg.input_scale)
    )


def probabilities(logits, head):
    return logits.sigmoid() if head == "sigmoid" else logits.softmax(dim=1)[:, 1:]
