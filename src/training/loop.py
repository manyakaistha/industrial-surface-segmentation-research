import contextlib
import json
import math
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from src.config import Config
from src.data.dataset import PseudoLabels, SurfaceDataset, load_records
from src.data.sampler import (
    DistributedWeightedSampler,
    PseudoMixSampler,
    fixed_canaries,
    sampling_weights,
    select_records,
)
from src.losses.segmentation import SegmentationLoss
from src.metrics.segmentation import (
    calibrate,
    competition_score_estimates,
    evaluate_probabilities,
    image_scores,
    postprocess,
    summarize_scores,
)
from src.models.segmentation import build_model, probabilities
from src.training.distributed import (
    broadcast_main,
    collect_rank_values,
    distributed_active,
    distributed_rank,
    distributed_world,
    initialize_distributed,
    reduce_training_logs,
)
from src.training.schedulers import build_scheduler
from src.utils.logging import (
    RunLogger,
    qualitative_logs,
    run_metadata,
    sha256_file,
    system_metrics,
)
from src.utils.seed import seed_everything, seed_worker, select_device, synchronize


def make_loader(dataset, cfg, training=False):
    generator = torch.Generator().manual_seed(cfg.seed + distributed_rank())
    cuda = select_device(cfg.device).type == "cuda"
    options = dict(num_workers=cfg.workers, pin_memory=cuda)
    if cfg.workers:
        options.update(
            persistent_workers=cfg.persistent_workers,
            prefetch_factor=cfg.prefetch_factor,
        )
        if distributed_active():
            options["multiprocessing_context"] = "spawn"
    sampler = None
    world = distributed_world()
    if training and world > 1:
        if cfg.batch_size % world:
            raise ValueError("global batch_size must be divisible by DDP world size")
        if cfg.sampling == "rare_sqrt":
            sampler = DistributedWeightedSampler(
                dataset.records, cfg, distributed_rank(), world
            )
        else:
            sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=world,
                rank=distributed_rank(),
                seed=cfg.seed,
                shuffle=True,
                drop_last=False,
            )
    elif training and cfg.sampling == "rare_sqrt":
        sampler = torch.utils.data.WeightedRandomSampler(
            sampling_weights(dataset.records, cfg),
            len(dataset),
            replacement=True,
            generator=generator,
        )
    if training and getattr(dataset, "pseudo", None) is not None:
        base = (
            sampler
            if sampler is not None
            else torch.utils.data.RandomSampler(dataset, generator=generator)
        )
        sampler = PseudoMixSampler(
            base,
            len(dataset),
            len(dataset.pseudo),
            cfg.pseudo_fraction,
            cfg.seed,
            distributed_rank(),
        )
    local_batch = cfg.batch_size // world if training else cfg.batch_size
    drop_last = bool(training and cfg.decoder == "UPerNet")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=local_batch,
        shuffle=training and sampler is None,
        sampler=sampler,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
        **options,
    )


def training_dataset(cfg, train_records):
    """Build training dataset; pseudo samples are restricted to training splits."""
    pseudo = (
        PseudoLabels(cfg, Path(cfg.output_dir) / "pseudo_cache")
        if cfg.pseudo_enabled
        else None
    )
    return SurfaceDataset(train_records, cfg, training=True, pseudo=pseudo)


def unwrapped_model(model):
    return (
        model.module
        if isinstance(
            model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)
        )
        else model
    )


def configure_cuda_model(model, cfg, device):
    if distributed_active():
        if distributed_rank() == 0:
            print(
                f"Using {distributed_world()} processes via DistributedDataParallel; "
                f"global batch={cfg.batch_size}, local batch={cfg.batch_size // distributed_world()}",
                flush=True,
            )
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
            torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
        return torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[torch.cuda.current_device()] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
    if device.type == "mps":
        # MPS BatchNorm backward rejects non-contiguous inputs (e.g. SegFormer fuse stage).
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.register_forward_pre_hook(
                    lambda _m, args: (args[0].contiguous(),) + tuple(args[1:])
                )
    if device.type != "cuda":
        return model
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    if (
        cfg.multi_gpu
        and cfg.parallel_backend == "data_parallel"
        and torch.cuda.device_count() > 1
    ):
        print(
            f"Using {torch.cuda.device_count()} CUDA GPUs via DataParallel", flush=True
        )
        return torch.nn.DataParallel(model)
    return model


def forward_probabilities(model, images, cfg):
    with torch.autocast(
        device_type=images.device.type, enabled=cfg.amp and images.device.type == "cuda"
    ):
        logits = model(images)
        p = probabilities(logits.float(), cfg.head)
        if cfg.tta:
            flipped = probabilities(model(images.flip(-1)).float(), cfg.head).flip(-1)
            p = (p + flipped) / 2
    return p


def ranks_agree_finite(finite, device):
    flag = torch.as_tensor(finite, dtype=torch.int32, device=device)
    if distributed_active():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def guarded_optimizer_step(model, optimizer, scaler, cfg, device):
    """Unscale gradients; synchronize AMP overflow skips across all ranks."""
    scaler.unscale_(optimizer)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    finite = torch.stack([torch.isfinite(g).all() for g in gradients]).all()
    if not ranks_agree_finite(finite, device):
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite unscaled gradient with AMP disabled")
        old_scale = scaler.get_scale()
        new_scale = old_scale * scaler.get_backoff_factor()
        if not math.isfinite(new_scale) or new_scale <= 0:
            raise FloatingPointError(f"Invalid AMP scale after overflow: {new_scale}")
        scaler.update(new_scale=new_scale)
        optimizer.zero_grad(set_to_none=True)
        return None
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
    if not ranks_agree_finite(torch.isfinite(norm), device):
        raise FloatingPointError(
            "Nonfinite clip norm despite finite unscaled gradients"
        )
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


class ModelEMA:
    """Rank-0 Exponential Moving Average of model weights with step warmup."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.steps = 0
        self.shadow = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].lerp_(v.detach().float(), 1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict_like(self, model):
        return {
            k: self.shadow[k].to(dtype=v.dtype, device=v.device)
            for k, v in model.state_dict().items()
        }


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    cfg,
    description="Training",
    epoch=0,
    numerical_guard=False,
    ema=None,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums = {}
    samples, norms = 0, []
    skipped_updates = optimizer_updates = 0
    synchronize(device)
    start = time.perf_counter()
    amp = cfg.amp and device.type == "cuda"
    progress = tqdm(
        loader,
        desc=description,
        unit="batch",
        dynamic_ncols=True,
        mininterval=1.0,
        disable=distributed_rank() != 0,
    )
    for step, batch in enumerate(progress):
        x, y = batch["image"], batch["mask"]
        weight = batch.get("sample_weight")
        is_pseudo = batch.get("pseudo")
        visible = y if weight is None else y.clamp_min(0)
        exposure = {
            "crop_fraction": float(x.shape[-1] != 800),
            "clean_fraction": float((visible.sum((1, 2, 3)) == 0).float().mean()),
        }
        exposure.update(
            {
                f"positive_fraction_{c}": float(
                    (visible[:, i] > 0.5).any(2).any(1).float().mean()
                )
                for i, c in enumerate("abcd")
            }
        )
        if weight is not None:
            exposure["pseudo_fraction"] = float(is_pseudo.float().mean())
            exposure["ignored_pixel_fraction"] = float((y < 0).any(1).float().mean())
            weight = weight.to(device, non_blocking=device.type == "cuda")
            if is_pseudo is not None:
                is_pseudo = is_pseudo.to(device, non_blocking=device.type == "cuda")
        x, y = (
            x.to(device, non_blocking=device.type == "cuda"),
            y.to(device, non_blocking=device.type == "cuda"),
        )
        group_size = min(
            cfg.accumulation,
            len(loader) - (step // cfg.accumulation) * cfg.accumulation,
        )
        update = (step + 1) % cfg.accumulation == 0 or step + 1 == len(loader)
        sync_context = (
            model.no_sync()
            if isinstance(model, torch.nn.parallel.DistributedDataParallel)
            and not update
            else contextlib.nullcontext()
        )
        with sync_context:
            with torch.autocast(device_type=device.type, enabled=amp):
                loss, parts = (
                    criterion(model(x), y)
                    if weight is None
                    else criterion(
                        model(x), y, sample_weight=weight, is_pseudo=is_pseudo
                    )
                )
            if numerical_guard and not ranks_agree_finite(
                torch.isfinite(loss.detach()), device
            ):
                raise FloatingPointError(
                    f"Nonfinite loss before backward: epoch={epoch + 1}, batch={step + 1}"
                )
            scaler.scale(loss / group_size).backward()
        if update:
            stepped = True
            if numerical_guard:
                norm = guarded_optimizer_step(model, optimizer, scaler, cfg, device)
                if norm is None:
                    skipped_updates += 1
                    stepped = False
                    if distributed_rank() == 0:
                        print(
                            f"AMP overflow: skipped update epoch={epoch + 1} batch={step + 1}; scale={scaler.get_scale()}",
                            flush=True,
                        )
                else:
                    norms.append(norm)
                    optimizer_updates += 1
            else:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                norms.append(float(norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if stepped and ema is not None:
                ema.update(unwrapped_model(model))
        size = x.shape[0]
        samples += size
        values = torch.stack(list(parts.values())).cpu().tolist()
        for k, v in zip(parts, values):
            sums[k] = sums.get(k, 0) + v * size
        for k, v in exposure.items():
            sums["exposure_" + k] = sums.get("exposure_" + k, 0) + v * size
        progress.set_postfix(
            loss=f"{sums['total'] / samples:.4f}",
            bce_ce=f"{sums['bce'] / samples:.4f}",
            dice_loss=f"{sums['dice'] / samples:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            samples=samples * distributed_world(),
            refresh=False,
        )
    synchronize(device)
    seconds = time.perf_counter() - start
    sums, samples, seconds = reduce_training_logs(sums, samples, norms, seconds, device)
    result = {
        (f"train/{k}" if k.startswith("exposure_") else f"train/loss_{k}"): v / samples
        for k, v in sums.items()
    } | {
        "train/gradient_norm": float(np.mean(norms)) if norms else 0.0,
        "train/seconds": seconds,
        "train/samples_per_sec": samples / seconds,
        "train/samples": samples,
    }
    if numerical_guard:
        if optimizer_updates == 0:
            raise FloatingPointError(
                f"No successful optimizer updates in epoch {epoch + 1}"
            )
        result.update(
            {
                "train/amp_skipped_updates": skipped_updates,
                "train/optimizer_updates": optimizer_updates,
                "train/amp_scale": scaler.get_scale(),
            }
        )
    return result


@torch.inference_mode()
def validate_epoch(
    model,
    loader,
    criterion,
    device,
    cfg,
    cache_dir,
    description="Validation",
    cache_predictions=True,
):
    model.eval()
    n = len(loader.dataset)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_predictions = cache_predictions or cfg.specialist_class >= 0
    probs = (
        np.lib.format.open_memmap(
            cache_dir / "probs.npy", mode="w+", dtype=np.float32, shape=(n, 4, 128, 800)
        )
        if cache_predictions
        else None
    )
    targets = (
        np.lib.format.open_memmap(
            cache_dir / "targets.npy", mode="w+", dtype=np.uint8, shape=(n, 4, 128, 800)
        )
        if cache_predictions
        else None
    )
    streamed = {key: [] for key in ("dice", "iou", "tp", "pred_area", "gt_area")}
    offset, total_loss = 0, 0.0
    progress = tqdm(
        loader, desc=description, unit="batch", dynamic_ncols=True, mininterval=1.0
    )
    for batch in progress:
        x, y = (
            batch["image"].to(device, non_blocking=device.type == "cuda"),
            batch["mask"].to(device, non_blocking=device.type == "cuda"),
        )
        with torch.autocast(
            device_type=device.type, enabled=cfg.amp and device.type == "cuda"
        ):
            logits = model(x)
            loss, _ = criterion(logits, y, distributed=False)
            p = probabilities(logits.float(), cfg.head)
            if cfg.tta:
                p = (
                    p + probabilities(model(x.flip(-1)).float(), cfg.head).flip(-1)
                ) / 2
        size = len(x)
        batch_probs = p.float().cpu().numpy()
        batch_targets = y.cpu().numpy().astype(np.uint8)
        if cache_predictions:
            probs[offset : offset + size] = batch_probs
            targets[offset : offset + size] = batch_targets
        else:
            for probability, target in zip(batch_probs, batch_targets):
                row = image_scores(
                    postprocess(probability, cfg.thresholds, cfg.min_area, cfg.head)[
                        None
                    ],
                    target[None],
                )
                for key in streamed:
                    streamed[key].append(row[key][0])
        offset += size
        total_loss += float(loss) * size
        progress.set_postfix(
            loss=f"{total_loss / offset:.4f}", images=offset, refresh=False
        )
    if cache_predictions:
        probs.flush()
        targets.flush()
        metrics, scores = evaluate_probabilities(
            probs, targets, cfg.thresholds, cfg.min_area, cfg.head
        )
    else:
        scores = {key: np.stack(rows) for key, rows in streamed.items()}
        metrics = summarize_scores(scores) | competition_score_estimates(scores)
    if cfg.specialist_class >= 0:
        c = cfg.specialist_class
        positive_dice, empty_correct = [], []
        for p, y in zip(probs, targets):
            isolated = np.zeros_like(p, dtype=np.float32)
            isolated[c] = p[c]
            pred = postprocess(isolated, cfg.thresholds, cfg.min_area, "sigmoid")
            if y[c].any():
                positive_dice.append(
                    float(image_scores(pred[None], y[None])["dice"][0, c])
                )
            else:
                empty_correct.append(float(not pred[c].any()))
        metrics["specialist_positive_dice"] = (
            float(np.mean(positive_dice)) if positive_dice else 0.0
        )
        metrics["specialist_specificity"] = (
            float(np.mean(empty_correct)) if empty_correct else 1.0
        )
        metrics[cfg.selection_metric] = (
            0.7 * metrics["specialist_positive_dice"]
            + 0.3 * metrics["specialist_specificity"]
        )
    metrics["loss"] = total_loss / n
    return metrics, scores, probs, targets


def build_optimizer(model, cfg):
    """Build AdamW with optional encoder LR scaling and zero weight decay on norms/biases."""
    if cfg.encoder_lr_scale == 1 and not cfg.zero_decay_norm_bias:
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        encoder = name.startswith(
            ("encoder.", "model.encoder.", "module.encoder.", "module.model.encoder.")
        )
        no_decay = cfg.zero_decay_norm_bias and (
            parameter.ndim <= 1 or "pos_embed" in name or "pos_block" in name
        )
        key = encoder, no_decay
        if key not in groups:
            groups[key] = dict(
                params=[],
                lr=cfg.lr * (cfg.encoder_lr_scale if encoder else 1),
                weight_decay=0.0 if no_decay else cfg.weight_decay,
            )
        groups[key]["params"].append(parameter)
    return torch.optim.AdamW(
        list(groups.values()), lr=cfg.lr, weight_decay=cfg.weight_decay
    )


def capture_rng(loader, device):
    state = dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        loader=loader.generator.get_state(),
    )
    if device.type == "cuda":
        if distributed_active():
            state["cuda_single"] = torch.cuda.get_rng_state()
        else:
            state["cuda"] = torch.cuda.get_rng_state_all()
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, loader, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    loader.generator.set_state(state["loader"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    if device.type == "cuda" and "cuda_single" in state:
        torch.cuda.set_rng_state(state["cuda_single"])
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def train_fold(cfg, fold, records=None):
    cfg.validate()
    cv2.setNumThreads(cfg.opencv_threads)
    rank, world = distributed_rank(), distributed_world()
    main = rank == 0
    seed_everything(cfg.seed + rank, cfg.deterministic)
    device = select_device(cfg.device)
    if device.type == "cuda" and distributed_active():
        device = torch.device("cuda", torch.cuda.current_device())
    records = records or load_records(cfg)
    train_records = select_records(records, fold, True, cfg.max_train_images)
    val_records = select_records(records, fold, False, cfg.max_val_images)
    out = Path(cfg.output_dir) / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists() and not cfg.resume:
        raise FileExistsError(f"{out}/best.pt exists; use a new output_dir or --resume")
    train_ds = training_dataset(cfg, train_records)
    pseudo = getattr(train_ds, "pseudo", None)
    val_ds = SurfaceDataset(val_records, cfg)
    train_loader, val_loader = (
        make_loader(train_ds, cfg, True),
        make_loader(val_ds, cfg),
    )
    print(
        f"Fold {fold}: device={device}, head={cfg.head}, train={len(train_ds)}, validation={len(val_ds)}, epochs={cfg.epochs}, batch_size={cfg.batch_size}",
        flush=True,
    )
    if pseudo is not None and main:
        print(
            f"Pseudo labels: {len(pseudo)} test strips from {pseudo.source}; "
            f"+{train_loader.sampler.extra} pseudo samples/epoch/rank (fraction={cfg.pseudo_fraction}, confidence={cfg.pseudo_confidence}, weight={cfg.pseudo_weight})",
            flush=True,
        )
    print("Loading model and encoder weights...", flush=True)
    model = build_model(cfg, pretrained=main and not bool(cfg.resume)).to(device)
    criterion = SegmentationLoss(cfg).to(device)
    model = configure_cuda_model(model, cfg, device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    start_epoch, best, stale = 0, -1.0, 0
    prior_wall_seconds = 0.0
    resume_rng = None
    if cfg.resume:
        if Path(cfg.resume).resolve().parent != out.resolve():
            raise ValueError("resume must use the checkpoint output directory")
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        old = Config.from_dict(ckpt["config"])
        runtime_keys = {
            "data_root",
            "folds_path",
            "output_dir",
            "device",
            "workers",
            "cache_images",
            "max_minutes",
            "resume",
            "calibrate_only",
            "calibration_workers",
            "opencv_threads",
            "wandb_mode",
            "wandb_entity",
            "wandb_project",
            "folds",
            "multi_gpu",
            "prefetch_factor",
            "persistent_workers",
            "allow_tf32",
            "parallel_backend",
            "diagnostic_interval",
            "calibrate_after_training",
            "pseudo_labels",
            "ddp_timeout_minutes",
        }
        for key in cfg.snapshot().keys() - runtime_keys:
            if key == "stream_validation":
                continue
            if getattr(old, key) != getattr(cfg, key):
                raise ValueError(f"resume config mismatch: {key}")
        if ckpt["fold"] != fold:
            raise ValueError("resume fold mismatch")
        unwrapped_model(model).load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best, stale = ckpt["epoch"] + 1, ckpt["best"], ckpt["stale"]
        if ckpt.get("world_size", 1) != world:
            raise ValueError("resume requires the same DDP world size")
        resume_rng = ckpt.get("rng_by_rank", [ckpt["rng"]])[rank]
        if "elapsed_seconds" in ckpt:
            prior_wall_seconds = ckpt["elapsed_seconds"]
        elif (out / "metrics.jsonl").exists():
            prior_wall_seconds = sum(
                json.loads(line).get("epoch_seconds", 0)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            )
    metadata = run_metadata(cfg, records, device)
    if cfg.resume and metadata["dataset_hashes"] != ckpt["metadata"]["dataset_hashes"]:
        raise ValueError("resume dataset/fold hash mismatch")
    metadata.update(
        cuda_devices_used=world
        if distributed_active() and device.type == "cuda"
        else len(model.device_ids)
        if isinstance(model, torch.nn.DataParallel)
        else int(device.type == "cuda"),
        distributed_world_size=world,
        local_batch_size=cfg.batch_size // world,
        local_batchnorm=True,
        effective_batch_size=cfg.batch_size * cfg.accumulation,
        optimizer_steps_per_epoch=math.ceil(len(train_loader) / cfg.accumulation),
        parameter_count=sum(p.numel() for p in model.parameters()),
        train_count=len(train_ds),
        val_count=len(val_ds),
        validation_is_full_fold=len(val_records)
        == sum(r["fold"] == fold for r in records),
    )
    if pseudo is not None:
        # Distinct key avoids colliding with cfg.snapshot()['pseudo_labels'] in RunLogger.
        metadata["pseudo_label_data"] = pseudo.metadata(cfg) | dict(
            pseudo_samples_per_epoch_per_rank=train_loader.sampler.extra
        )
    if cfg.sampling == "rare_sqrt":
        weights = sampling_weights(train_records, cfg).numpy()
        present = np.array(
            [[bool(v.strip()) for v in r["rles"]] for r in train_records]
        )
        metadata["expected_sampled_class_prevalence"] = (
            weights @ present / weights.sum()
        ).tolist()
        metadata["expected_sampled_clean_prevalence"] = float(
            weights[present.sum(1) == 0].sum() / weights.sum()
        )
    logger = RunLogger(cfg, metadata, fold, out) if main else None
    if resume_rng is not None:
        restore_rng(resume_rng, train_loader, device)
    start = time.perf_counter()
    if device.type == "cuda":
        for index in (
            [torch.cuda.current_device()]
            if distributed_active()
            else range(torch.cuda.device_count())
        ):
            torch.cuda.reset_peak_memory_stats(index)
    ema = (
        ModelEMA(unwrapped_model(model), cfg.ema_decay)
        if (main and cfg.ema_decay > 0)
        else None
    )
    canaries = fixed_canaries(val_records)
    try:
        for epoch in range(0) if cfg.calibrate_only else range(start_epoch, cfg.epochs):
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            if main:
                print(f"\nFold {fold} | epoch {epoch + 1}/{cfg.epochs}", flush=True)
            epoch_start = time.perf_counter()
            use_guard = cfg.pseudo_soft or cfg.decoder in ("UPerNet", "FPN")
            logs = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                cfg,
                f"Fold {fold} epoch {epoch + 1}/{cfg.epochs} train",
                epoch=epoch,
                numerical_guard=use_guard,
                ema=ema,
            )
            rank_system = collect_rank_values(system_metrics(device))
            use_ema_for_ckpt = False
            if main:
                val_start = time.perf_counter()
                raw_model = unwrapped_model(model)
                metrics, scores, probs, targets = validate_epoch(
                    raw_model,
                    val_loader,
                    criterion,
                    device,
                    cfg,
                    out / "cache",
                    f"Fold {fold} validation",
                    cache_predictions=not (
                        cfg.stream_validation and cfg.diagnostic_interval == 0
                    ),
                )
                if ema is not None and (epoch + 1) >= max(2, cfg.warmup_epochs + 1):
                    raw_backup = {
                        k: v.detach().cpu().clone()
                        for k, v in raw_model.state_dict().items()
                    }
                    raw_model.load_state_dict(ema.state_dict_like(raw_model))
                    ema_metrics, ema_scores, ema_probs, ema_targets = validate_epoch(
                        raw_model,
                        val_loader,
                        criterion,
                        device,
                        cfg,
                        out / "cache",
                        f"Fold {fold} EMA validation",
                        cache_predictions=not (
                            cfg.stream_validation and cfg.diagnostic_interval == 0
                        ),
                    )
                    raw_model.load_state_dict(raw_backup)
                    del raw_backup
                    logs["val/raw_selection_score"] = metrics[cfg.selection_metric]
                    logs["val/ema_selection_score"] = ema_metrics[cfg.selection_metric]
                    if (
                        ema_metrics[cfg.selection_metric]
                        >= metrics[cfg.selection_metric]
                    ):
                        use_ema_for_ckpt = True
                        metrics, scores, probs, targets = (
                            ema_metrics,
                            ema_scores,
                            ema_probs,
                            ema_targets,
                        )
                    else:
                        del ema_probs, ema_targets
                    logs["val/ema_selected"] = float(use_ema_for_ckpt)
                logs.update({f"val/{k}": v for k, v in metrics.items()})
                logs.update(
                    {
                        "epoch": epoch + 1,
                        "train/lr": optimizer.param_groups[0]["lr"],
                        "val/seconds": time.perf_counter() - val_start,
                    }
                )
                logs.update(rank_system[0])
                for local_system in rank_system[1:]:
                    logs.update(
                        {
                            k: v
                            for k, v in local_system.items()
                            if k.startswith("system/gpu")
                        }
                    )
                if world > 1:
                    logs["system/rss_all_ranks_mb"] = sum(
                        m["system/rss_mb"] for m in rank_system
                    )
                extras = {}
                if (
                    cfg.diagnostic_interval
                    and (epoch + 1) % cfg.diagnostic_interval == 0
                ):
                    logger.history.append(logs.copy())
                    print(
                        "Validation complete; generating W&B diagnostics...", flush=True
                    )
                    extras = qualitative_logs(
                        val_ds, probs, targets, scores, cfg, canaries, logger
                    )
                    logger.history.pop()
                logs["epoch_seconds"] = time.perf_counter() - epoch_start
                logger.log(logs, extras)
            else:
                metrics = None
            metrics = broadcast_main(metrics)
            selection_score = metrics[cfg.selection_metric]
            logs_selection = {
                "selection_metric": cfg.selection_metric,
                "selection_score": selection_score,
            }
            improved = selection_score > best
            best = max(best, selection_score)
            stale = 0 if improved else stale + 1
            scheduler.step()
            rank_rngs = collect_rank_values(capture_rng(train_loader, device))
            if main:
                save_weights = {
                    k: v.detach().cpu()
                    for k, v in (
                        ema.state_dict_like(unwrapped_model(model))
                        if use_ema_for_ckpt
                        else unwrapped_model(model).state_dict()
                    ).items()
                }
                checkpoint = dict(
                    model={
                        k: v.detach().cpu()
                        for k, v in unwrapped_model(model).state_dict().items()
                    },
                    config=cfg.snapshot(),
                    fold=fold,
                    epoch=epoch,
                    best=best,
                    stale=stale,
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=rank_rngs[0],
                    rng_by_rank=rank_rngs,
                    world_size=world,
                    metadata=metadata,
                    elapsed_seconds=prior_wall_seconds + time.perf_counter() - start,
                    **logs_selection,
                )
                torch.save(checkpoint, out / "last.tmp")
                (out / "last.tmp").replace(out / "last.pt")
                if improved:
                    best_ckpt = dict(
                        checkpoint, model=save_weights, ema_selected=use_ema_for_ckpt
                    )
                    print(
                        f"New best checkpoint (ema={use_ema_for_ckpt}): {cfg.selection_metric}={best:.5f}",
                        flush=True,
                    )
                    torch.save(best_ckpt, out / "best.tmp")
                    (out / "best.tmp").replace(out / "best.pt")
                print(
                    f"fold {fold} epoch {epoch + 1}: loss={logs['train/loss_total']:.4f} "
                    f"dice={metrics['dice_mean']:.5f} foreground={metrics['foreground_dice']:.5f} "
                    f"selected={selection_score:.5f} ema={use_ema_for_ckpt} seconds={logs['epoch_seconds']:.1f}",
                    flush=True,
                )
                del probs, targets
            stop = stale >= cfg.patience or bool(
                cfg.max_minutes
                and (time.perf_counter() - start) / 60 >= cfg.max_minutes
            )
            if broadcast_main(stop if main else None):
                break
        summary = None
        if main:
            print(f"Fold {fold}: evaluating best checkpoint...", flush=True)
            ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            unwrapped_model(model).load_state_dict(ckpt["model"])
            metrics, scores, probs, targets = validate_epoch(
                unwrapped_model(model),
                val_loader,
                criterion,
                device,
                cfg,
                out / "cache",
                f"Fold {fold} validation",
            )
            if cfg.calibrate_after_training:
                calibration = calibrate(probs, targets, cfg, logger)
                tuned, tuned_scores = evaluate_probabilities(
                    probs,
                    targets,
                    calibration["thresholds"],
                    calibration["min_area"],
                    cfg.head,
                )
            else:
                calibration = dict(
                    thresholds=list(cfg.thresholds),
                    min_area=list(cfg.min_area),
                    skipped=True,
                    reason="Deferred to external held-out/OOF calibration",
                    fixed_dice=metrics["dice_mean"],
                    tuned_dice=metrics["dice_mean"],
                )
                tuned, tuned_scores = metrics, scores
            calibration.update(
                checkpoint_sha256=sha256_file(out / "best.pt"),
                checkpoint_name="best.pt",
                head=cfg.head,
                tta=cfg.tta,
            )
            (out / "calibration.json").write_text(json.dumps(calibration, indent=2))
            np.savez_compressed(
                out / "oof_scores.npz",
                image_ids=np.array([r["image_id"] for r in val_records]),
                **scores,
                **{f"tuned_{k}": v for k, v in tuned_scores.items()},
            )
            logger.artifact(
                out / "best.pt", f"{cfg.encoder}-{cfg.head}-fold{fold}-best"
            )
            logger.artifact(
                out / "calibration.json",
                f"{cfg.encoder}-{cfg.head}-fold{fold}-calibration",
                "calibration",
            )
            summary = dict(
                fold=fold,
                best_epoch=ckpt["epoch"] + 1,
                selection_metric=cfg.selection_metric,
                best_selection_score=ckpt["best"],
                fixed_metrics=metrics,
                tuned_metrics=tuned,
                thresholds=calibration["thresholds"],
                min_area=calibration["min_area"],
                train_wall_seconds=prior_wall_seconds + time.perf_counter() - start,
                full_fold=metadata["validation_is_full_fold"],
                val_count=len(val_records),
            )
            logger.finish(summary)
            print(
                f"Fold {fold} complete: best epoch={summary['best_epoch']}, fixed Dice={metrics['dice_mean']:.5f}, calibrated Dice={tuned['dice_mean']:.5f}",
                flush=True,
            )
        return broadcast_main(summary)
    except BaseException:
        if logger is not None:
            logger.run.finish(exit_code=1)
        raise


def aggregate_oof(cfg, summaries):
    arrays = [
        np.load(Path(cfg.output_dir) / f"fold{s['fold']}" / "oof_scores.npz")
        for s in summaries
    ]
    ids = np.concatenate([a["image_ids"] for a in arrays])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate OOF image IDs")
    scores = {
        k: np.concatenate([a[k] for a in arrays])
        for k in ("dice", "iou", "tp", "pred_area", "gt_area")
    }
    result = dict(
        folds=[s["fold"] for s in summaries],
        covered_images=len(ids),
        complete_five_fold_oof=len(ids) == 11393 and len(summaries) == 5,
        fixed_metrics=summarize_scores(scores) | competition_score_estimates(scores),
        fold_dice_std=float(
            np.std([s["fixed_metrics"]["dice_mean"] for s in summaries])
        )
        if len(summaries) > 1
        else None,
        tuned_dice_mean=float(np.concatenate([a["tuned_dice"] for a in arrays]).mean()),
        train_wall_seconds=sum(s["train_wall_seconds"] for s in summaries),
        per_fold_calibration={
            str(s["fold"]): dict(thresholds=s["thresholds"], min_area=s["min_area"])
            for s in summaries
        },
    )
    if all("tuned_pred_area" in a for a in arrays):
        tuned = {k: np.concatenate([a[f"tuned_{k}"] for a in arrays]) for k in scores}
        result["tuned_metrics"] = summarize_scores(tuned) | competition_score_estimates(
            tuned
        )
    for key in ("foreground_dice", "score_pair_proxy", "score_pixel_proxy"):
        result[f"fold_{key}_std"] = (
            float(np.std([s["fixed_metrics"][key] for s in summaries]))
            if len(summaries) > 1
            else None
        )
    Path(cfg.output_dir, "cv_summary.json").write_text(json.dumps(result, indent=2))
    return result


def train_all(cfg):
    owned = initialize_distributed(cfg)
    try:
        if distributed_rank() == 0:
            print(
                f"Loading dataset and canonical folds from {cfg.folds_path}...",
                flush=True,
            )
        records = load_records(cfg)
        if distributed_rank() == 0:
            print(
                f"Loaded {len(records)} training images; requested folds={cfg.folds}",
                flush=True,
            )
        summaries = [train_fold(cfg, fold, records) for fold in cfg.folds]
        if distributed_rank() == 0:
            result = aggregate_oof(cfg, summaries)
            logger = RunLogger(
                cfg,
                run_metadata(cfg, records, select_device(cfg.device)),
                "cv",
                Path(cfg.output_dir) / "cv",
            )
            logger.finish(result)
        broadcast_main(True)
        if cfg.pseudo_enabled and distributed_rank() == 0:
            shutil.rmtree(Path(cfg.output_dir) / "pseudo_cache", ignore_errors=True)
        return summaries
    except BaseException:
        if distributed_active():
            # Emit rank traceback immediately before dist.destroy_process_group() in finally.
            print(
                f"[rank {distributed_rank()}] training failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
        raise
    finally:
        if owned:
            dist.destroy_process_group()
