import math
import torch


def build_scheduler(optimizer, cfg):
    def factor(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / max(1, cfg.warmup_epochs)
        progress = min(
            1, (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs - 1)
        )
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
