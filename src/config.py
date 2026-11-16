from dataclasses import dataclass, field, asdict
import json
from pathlib import Path

CLASSES = ('defect_a', 'defect_b', 'defect_c', 'defect_d')
HEIGHT, WIDTH = 128, 800

@dataclass
class Config:
    data_root: str = 'data/public'
    folds_path: str = 'reports/folds.csv'
    output_dir: str = 'runs/baseline'
    folds: list = field(default_factory=lambda: [0])
    seed: int = 42
    device: str = 'auto'
    encoder: str = 'resnet34'
    decoder: str = 'Unet'
    encoder_weights: str = 'imagenet'
    specialist_class: int = -1
    head: str = 'sigmoid'
    decoder_channels: list = field(default_factory=lambda: [128, 64, 32, 16, 8])
    decoder_attention: str = ''
    encoder_output_stride: int = 16
    decoder_atrous_rates: list = field(default_factory=lambda: [12, 24, 36])
    input_scale: int = 1
    detail_basis: str = 'spatial'
    detail_width: int = 32
    epochs: int = 30
    batch_size: int = 8
    workers: int = 0
    cache_images: int = 0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    encoder_lr_scale: float = 1.0
    zero_decay_norm_bias: bool = False
    stream_validation: bool = False
    warmup_epochs: int = 2
    min_lr_ratio: float = 0.01
    accumulation: int = 1
    clip_grad: float = 1.0
    patience: int = 8
    amp: bool = True
    deterministic: bool = True
    multi_gpu: bool = False
    parallel_backend: str = 'data_parallel'
    ddp_timeout_minutes: float = 30.0   # DDP process-group collective timeout (torch default for NCCL is 2 h)
    prefetch_factor: int = 2
    persistent_workers: bool = True
    allow_tf32: bool = False
    clahe: bool = False
    std_floor: float = 1.0
    augmentation: dict = field(default_factory=lambda: dict(hflip=0.5, vflip=0.5, gamma=0.2, contrast=0.2, noise=0.1))
    pos_weight: list = field(default_factory=lambda: [20.0, 20.0, 7.0849890676, 9.7254021980])
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    overlap_loss: str = 'dice'
    norm_steel_only: bool = False  # per-image z-score over steel pixels only (excludes black margins)
    presence_weight: float = 0.0   # pair-level BCE on top-k mean class probability (0 = off)
    presence_topk: int = 64
    dice_reduction: str = 'positive_pairs'
    sampling: str = 'natural'
    sampling_max_weight: float = 4.0
    test_mix_weights: str = ''
    selection_metric: str = 'dice_mean'
    calibration_objective: str = 'dice_mean'
    thresholds: list = field(default_factory=lambda: [0.5]*4)
    min_area: list = field(default_factory=lambda: [50, 0, 100, 100])
    tta: bool = False
    threshold_grid: list = field(default_factory=lambda: [round(0.3+0.05*i, 2) for i in range(11)])
    area_grid: list = field(default_factory=lambda: [0, 10, 50, 100, 200, 500])
    calibration_rounds: int = 1
    calibration_workers: int = 4
    opencv_threads: int = 1
    wandb_mode: str = 'auto'
    wandb_entity: str = ''
    wandb_project: str = ''
    shortcut_alert_gap: float = 0.1
    max_train_images: int = 0
    max_val_images: int = 0
    max_minutes: float = 0.0
    resume: str = ''
    calibrate_only: bool = False
    diagnostic_interval: int = 1
    calibrate_after_training: bool = True
    init_checkpoint: str = ''
    init_checkpoint_mode: str = 'full'
    training_crop_width: int = 800
    mixed_crop_width: int = 384
    mixed_crop_batches: bool = False
    positive_crop_probability: float = 0.0
    # Transductive self-training on unlabeled test strips (off unless pseudo_fraction > 0).
    pseudo_labels: str = ''          # npz from scripts/make_pseudo_labels.py; absolute or relative to data_root
    pseudo_fraction: float = 0.0     # share of each training epoch drawn uniformly from the pseudo set
    pseudo_confidence: float = 0.0   # pixels with conf/255 below this become ignore
    pseudo_weight: float = 1.0       # loss multiplier for pseudo samples

    @property
    def pseudo_enabled(self):
        return self.pseudo_fraction > 0

    def validate(self):
        if self.ddp_timeout_minutes <= 0:
            raise ValueError('ddp_timeout_minutes must be positive')
        if not 0 <= self.pseudo_fraction <= 0.9:
            raise ValueError('pseudo_fraction must be in [0, 0.9]')
        if self.pseudo_fraction > 0 and not self.pseudo_labels:
            raise ValueError('pseudo_fraction > 0 requires pseudo_labels')
        if not 0 <= self.pseudo_confidence <= 1 or self.pseudo_weight <= 0:
            raise ValueError('pseudo_confidence must be in [0,1] and pseudo_weight positive')
        if self.pseudo_fraction > 0 and self.specialist_class != -1:
            raise ValueError('pseudo labels require a generalist model (specialist_class=-1)')
        if self.mixed_crop_batches and (self.training_crop_width != 800 or self.positive_crop_probability != 0):
            raise ValueError('mixed crops require full-strip dataset transforms and uniform offsets')
        if self.mixed_crop_width < 32 or self.mixed_crop_width >= 800 or self.mixed_crop_width % 32:
            raise ValueError('mixed_crop_width must be a multiple of 32 below 800')
        if self.overlap_loss not in ('dice', 'lovasz_softmax'):
            raise ValueError('overlap_loss must be dice or lovasz_softmax')
        if self.overlap_loss == 'lovasz_softmax' and (self.head != 'softmax' or self.specialist_class != -1):
            raise ValueError('lovasz_softmax requires a generalist softmax head')
        if self.init_checkpoint_mode not in ('full', 'encoder', 'detail_parent'):
            raise ValueError('init_checkpoint_mode must be full, encoder or detail_parent')
        if self.detail_basis not in ('spatial', 'haar') or self.detail_width < 8:
            raise ValueError('detail_basis must be spatial/haar and detail_width >= 8')
        if self.decoder == 'DetailSegformer' and (self.head != 'softmax' or self.specialist_class != -1 or self.input_scale != 2 or not self.encoder.startswith('mit_')):
            raise ValueError('DetailSegformer requires a generalist MiT 2x softmax parent')
        if self.init_checkpoint_mode == 'detail_parent' and self.decoder != 'DetailSegformer':
            raise ValueError('detail_parent initialization requires DetailSegformer')
        if self.encoder_lr_scale <= 0:
            raise ValueError('encoder_lr_scale must be positive')
        if self.encoder_output_stride not in (8, 16) or len(self.decoder_atrous_rates)!=3 or any(not isinstance(v,int) or v<1 for v in self.decoder_atrous_rates):
            raise ValueError("invalid DeepLab stride/atrous rates")
        if self.specialist_class not in (-1, 0, 1, 2, 3):
            raise ValueError("specialist_class must be -1 or 0..3")
        if self.training_crop_width not in (384, 400, 800):
            raise ValueError('training_crop_width must be 384, 400 or 800 (no geometric distortion)')
        if not 0 <= self.positive_crop_probability <= 1:
            raise ValueError('positive_crop_probability must be in [0,1]')
        if self.resume and self.init_checkpoint:
            raise ValueError('choose resume or init_checkpoint, not both')
        if self.diagnostic_interval < 0:
            raise ValueError('diagnostic_interval must be nonnegative (0 disables media diagnostics)')
        if self.parallel_backend not in ('data_parallel', 'ddp'):
            raise ValueError('parallel_backend must be data_parallel or ddp')
        if self.head not in ('sigmoid', 'softmax'):
            raise ValueError('head must be sigmoid or softmax')
        if self.input_scale not in (1, 2, 3, 4) or self.decoder_attention not in ('', 'scse'):
            raise ValueError('input_scale must be 1-4; decoder_attention must be empty or scse')
        if self.decoder_attention and self.decoder not in ('Unet', 'UnetPlusPlus'):
            raise ValueError('decoder attention requires Unet or UnetPlusPlus')
        if self.dice_reduction not in ('positive_pairs', 'class_balanced'):
            raise ValueError('invalid dice_reduction')
        if self.sampling not in ('natural', 'rare_sqrt') or self.sampling_max_weight < 1:
            raise ValueError('invalid sampling policy')
        if self.selection_metric not in ('dice_mean', 'foreground_dice', 'score_pair_proxy', 'score_pixel_proxy'):
            raise ValueError('invalid selection_metric')
        if self.calibration_objective not in ('dice_mean', 'score_pair_proxy'):
            raise ValueError('invalid calibration_objective')
        if self.device not in ('auto', 'cuda', 'mps', 'cpu'):
            raise ValueError('invalid device')
        if self.wandb_mode not in ('auto', 'online', 'offline', 'disabled'):
            raise ValueError('invalid wandb_mode')
        if not self.folds or len(set(self.folds)) != len(self.folds) or any(f not in range(5) for f in self.folds):
            raise ValueError('folds must be unique integers 0..4')
        if min(self.batch_size, self.accumulation, self.epochs) < 1 or self.lr <= 0:
            raise ValueError('positive batch_size, accumulation, epochs, lr required')
        if len(self.thresholds) != 4 or any(not 0 <= x <= 1 for x in self.thresholds):
            raise ValueError('four thresholds in [0,1] required')
        if len(self.min_area) != 4 or any(x < 0 for x in self.min_area):
            raise ValueError('four nonnegative areas required')
        if len(self.pos_weight) != 4 or any(x <= 0 for x in self.pos_weight):
            raise ValueError('four positive loss weights required')
        if self.workers < 0 or self.prefetch_factor < 1:
            raise ValueError('invalid loader/autotuning sizes')
        if self.calibration_rounds < 1:
            raise ValueError('calibration_rounds must be positive')
        if self.calibration_workers < 0 or self.opencv_threads < 1:
            raise ValueError('invalid CPU thread counts')
        if self.calibrate_only and not self.resume:
            raise ValueError('calibrate_only requires a resume checkpoint')
        return self

    def snapshot(self):
        return asdict(self)

def load_config(path=None, **overrides):
    values = json.loads(Path(path).read_text()) if path else {}
    # W&B snapshots include provenance and can be replayed directly.
    if 'git_sha' in values and 'dataset_hashes' in values:
        values = {k:v for k,v in values.items() if k in Config.__dataclass_fields__}
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**values).validate()
