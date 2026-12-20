"""Single-node torchrun distributed training lifecycle."""

import os
from datetime import timedelta
import torch
import torch.distributed as dist
from src.utils.seed import select_device


def distributed_active():
    return dist.is_available() and dist.is_initialized()


def distributed_rank():
    return dist.get_rank() if distributed_active() else 0


def distributed_world():
    return dist.get_world_size() if distributed_active() else 1


def initialize_distributed(cfg):
    """Return ownership flag; one CUDA process per LOCAL_RANK, CPU/Gloo for tests."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1 or distributed_active():
        if (
            cfg.parallel_backend == "ddp"
            and cfg.multi_gpu
            and select_device(cfg.device).type == "cuda"
            and torch.cuda.device_count() > 1
            and not distributed_active()
        ):
            raise ValueError(
                "DDP requires torchrun; run: uv run torchrun --standalone --nproc_per_node=2 -m src.train --config ..."
            )
        return False
    if cfg.parallel_backend != "ddp":
        raise ValueError("torchrun requires parallel_backend=ddp")
    if cfg.batch_size % world:
        raise ValueError("global batch_size must be divisible by DDP world size")
    device = select_device(cfg.device)
    if device.type == "mps":
        raise ValueError("MPS uses single-process training, not DDP")
    if device.type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        backend="nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(minutes=cfg.ddp_timeout_minutes),
    )
    return True


def broadcast_main(value):
    if not distributed_active():
        return value
    values = [value if distributed_rank() == 0 else None]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def collect_rank_values(value):
    if not distributed_active():
        return [value]
    values = [None] * distributed_world()
    dist.all_gather_object(values, value)
    return values


def reduce_training_logs(sums, samples, norms, seconds, device):
    if distributed_active():
        keys = sorted(sums)
        values = torch.tensor(
            [sums[k] for k in keys] + [samples], dtype=torch.float64, device=device
        )
        dist.all_reduce(values)
        reduced = values.cpu().tolist()
        sums = dict(zip(keys, reduced[:-1]))
        samples = int(reduced[-1])
        duration = torch.tensor(seconds, dtype=torch.float64, device=device)
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        seconds = float(duration)
    return sums, samples, seconds
