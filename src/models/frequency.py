"""Native rectangular frequency candidates and an interpolation-matched control."""
import torch
from torch import nn
import torch.nn.functional as F


class FrequencyDecoder(nn.Module):
    def __init__(self, decoder, frequency):
        super().__init__()
        self.mlp_stage=decoder.mlp_stage
        self.fuse_stage=decoder.fuse_stage
        self.frequency=frequency
        if frequency:
            from .frequency_vendor.freqfusion import FreqFusion
            self.filters=nn.ModuleList([FreqFusion(64,64,compressed_channels=32,feature_resample=True,
                 lowpass_kernel=5,highpass_kernel=3,up_group=1) for _ in range(3)])

    def forward(self,features):
        raw=features[2:] if features[1].shape[1]==0 else features[1:]
        projected=[layer(x).contiguous() for layer,x in zip(self.mlp_stage,raw[::-1])]
        high=projected[-1];half=(high.shape[-2]//2,high.shape[-1]//2)
        resized=[];highs=[]
        for i,low in enumerate(projected[:-1]):
            low=F.interpolate(low,size=half,mode='bilinear',align_corners=False)
            if self.frequency:
                _,h,l=self.filters[i](high,low)
                highs.append(h);resized.append(l)
            else:
                resized.append(F.interpolate(low,size=high.shape[-2:],mode='bilinear',align_corners=False))
        resized.append(torch.stack(highs).mean(0) if highs else high)
        return self.fuse_stage(torch.cat(resized,1))


class RectangularWPFormer(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        from .frequency_vendor.wpformer import WPFormer
        self.network=WPFormer(channel=64)
        if pretrained:
            url='https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth'
            state=torch.hub.load_state_dict_from_url(url,map_location='cpu',check_hash=False)
            state={k:v for k,v in state.items() if not k.startswith('head.')}
            self.network.backbone.load_state_dict(state,strict=True)
        # These upstream branches never contribute to returned final mask.
        for name in ('latlayer4','outconv4'):
            getattr(self.network,name).requires_grad_(False)
        self.network.SegHeads[0].requires_grad_(False)
        for layer in self.network.transformer_cross_attention_layers:
            # Upstream CrossAttentionLayer.forward_post directly returns its custom attention.
            layer.norm.requires_grad_(False)
            for mscw in (layer.multihead_attn.mscw1, layer.multihead_attn.mscw2):
                mscw.conv.requires_grad_(False)
                mscw.linear.requires_grad_(False)

    def forward(self,x):
        if x.shape[1]!=1:raise ValueError('Expected one normalized grayscale channel')
        return self.network(x.repeat(1,3,1,1))[-1]


def build_frequency_model(cfg,pretrained):
    if cfg.decoder=='WPFormer':
        if cfg.encoder!='pvt_v2_b2':raise ValueError('WPFormer uses PVTv2-B2')
        return RectangularWPFormer(pretrained)
    import segmentation_models_pytorch as smp
    model=smp.Segformer(encoder_name=cfg.encoder,encoder_weights=cfg.encoder_weights if pretrained and cfg.encoder_weights!='none' else None,
                        in_channels=1,classes=5,decoder_segmentation_channels=64)
    model.decoder=FrequencyDecoder(model.decoder,cfg.decoder=='FreqSegformer')
    return model
