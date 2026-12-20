import json
import os
import netrc
import hashlib
import platform
import subprocess
import importlib.metadata
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import wandb
from tqdm.auto import tqdm
from src.config import CLASSES
from src.metrics.segmentation import component_areas, postprocess
from src.training.distributed import distributed_active


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_metadata(cfg, records, device):
    def git(args):
        try:
            return subprocess.check_output(
                ["git"] + args, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    versions = {}
    for pkg in (
        "torch",
        "torchvision",
        "segmentation-models-pytorch",
        "timm",
        "wandb",
        "numpy",
        "opencv-python",
        "opencv-python-headless",
        "psutil",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    manifests = {}
    counts = {}
    for split in ("train", "test"):
        paths = sorted((Path(cfg.data_root) / split).glob("*.jpg"))
        counts[split] = len(paths)
        manifest = "\n".join(f"{p.name}:{p.stat().st_size}" for p in paths)
        manifests[split] = hashlib.sha256(manifest.encode()).hexdigest()
    return dict(
        git_sha=git(["rev-parse", "HEAD"]),
        git_dirty=bool(git(["status", "--porcelain"])),
        dataset_hashes={
            "train_csv": sha256_file(Path(cfg.data_root) / "train.csv"),
            "sample_submission": sha256_file(
                Path(cfg.data_root) / "sample_submission.csv"
            ),
            "folds": sha256_file(cfg.folds_path),
            "image_name_size_manifest": manifests,
        },
        dataset_counts=counts,
        image_size=[128, 800],
        model_input_size=[128 * cfg.input_scale, 800 * cfg.input_scale],
        hardware=dict(
            device=str(device),
            platform=platform.platform(),
            processor=platform.processor(),
            cuda_name=torch.cuda.get_device_name() if device.type == "cuda" else None,
        ),
        package_versions=versions,
    )


def resolve_wandb_key():
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            auth = netrc.netrc().authenticators("api.wandb.ai")
            key = auth[2] if auth else None
        except (OSError, netrc.NetrcParseError):
            pass
    return key


class RunLogger:
    def __init__(self, cfg, metadata, fold, out, job_type="train"):
        self.cfg, self.out, self.history = cfg, Path(out), []
        self.artifact_status = []
        self.out.mkdir(parents=True, exist_ok=True)
        config = dict(**cfg.snapshot(), **metadata, fold=fold)
        self.config_path = self.out / "config.json"
        self.config_path.write_text(json.dumps(config, indent=2))
        key = resolve_wandb_key()
        mode = (
            cfg.wandb_mode
            if cfg.wandb_mode != "auto"
            else os.getenv("WANDB_MODE") or ("online" if key else "offline")
        )
        if mode == "online" and not key:
            mode = "offline"
        if key and mode == "online":
            os.environ["WANDB_API_KEY"] = key
        kwargs = dict(
            config=config,
            mode=mode,
            dir=str(self.out),
            name=f"{cfg.encoder}-{cfg.head}-fold{fold}-seed{cfg.seed}",
            job_type=job_type,
        )
        if cfg.wandb_project:
            kwargs["project"] = cfg.wandb_project
        if cfg.wandb_entity:
            kwargs["entity"] = cfg.wandb_entity
        try:
            self.run = wandb.init(**kwargs)
        except wandb.errors.Error:
            if mode != "online":
                raise
            print("W&B online unavailable; preserving complete offline logs.")
            kwargs["mode"] = "offline"
            self.run = wandb.init(**kwargs)
        self.run.define_metric("epoch")
        for prefix in ("train/*", "val/*", "system/*", "curves/*"):
            self.run.define_metric(prefix, step_metric="epoch")
        self.run.define_metric("val/dice_mean", summary="max")
        for metric in ("foreground_dice", "score_pair_proxy", "score_pixel_proxy"):
            self.run.define_metric(f"val/{metric}", summary="max")
        for path in (self.config_path, Path(cfg.folds_path)):
            self.run.save(
                str(path.resolve()), base_path=str(path.resolve().parent), policy="now"
            )

    def log(self, metrics, extra=None):
        self.history.append(metrics.copy())
        with (self.out / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
        self.run.log(dict(metrics, **(extra or {})))

    def log_sweeps(self, threshold_curve, area_curve, trials, metric="dice_mean"):
        th = wandb.Table(data=threshold_curve, columns=["tau", metric])
        ar = wandb.Table(data=area_curve, columns=["min_area", metric])
        prefix = "calibration" if metric == "dice_mean" else f"calibration/{metric}"
        self.run.log(
            {
                f"{prefix}/threshold_curve": wandb.plot.line(
                    th, "tau", metric, title=f"Fixed-area threshold sweep: {metric}"
                ),
                f"{prefix}/area_curve": wandb.plot.line(
                    ar,
                    "min_area",
                    metric,
                    title=f"Fixed-threshold area sweep: {metric}",
                ),
                f"{prefix}/joint_trials": wandb.Table(
                    data=trials, columns=["round", "class", "tau", "min_area", metric]
                ),
            }
        )

    def artifact(self, path, name, kind="model"):
        path = Path(path)
        identity = dict(
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
            filename=path.name,
            source_run_id=str(self.run.id),
        )
        artifact = wandb.Artifact(name, type=kind, metadata=identity)
        artifact.add_file(str(path))
        logged = self.run.log_artifact(artifact)
        if self.run.settings.mode == "online":
            try:
                logged.wait(timeout=180)
            except (ValueError, RuntimeError) as error:
                if "Invalid Client ID digest" not in str(error):
                    raise
                print(
                    f"W&B rejected artifact {name}; saving as a run file: {error}",
                    flush=True,
                )
                self.run.save(
                    str(Path(path).resolve()),
                    base_path=str(Path(path).resolve().parent),
                    policy="now",
                )
                self.artifact_status.append(
                    dict(
                        name=name,
                        path=str(path),
                        status="run_file_fallback",
                        error=str(error),
                        **identity,
                    )
                )
                self.log({f"logging/artifact_error/{name}": str(error)})
                return
        online = self.run.settings.mode == "online"
        mode = self.run.settings.mode
        status = dict(
            name=name,
            path=str(path),
            status="artifact"
            if online
            else ("offline_artifact" if mode == "offline" else "disabled"),
            **identity,
        )
        if online:
            status.update(
                qualified_name=str(logged.qualified_name), version=str(logged.version)
            )
            print(
                f"W&B committed {kind}: {status['qualified_name']} ({identity['size_bytes']:,} bytes, SHA256={identity['sha256']})",
                flush=True,
            )
        elif mode == "offline":
            print(
                f"W&B offline: {name} recorded locally; no online upload confirmed.",
                flush=True,
            )
        else:
            print(
                f"W&B disabled: artifact upload skipped for {name}; source file retained.",
                flush=True,
            )
        self.artifact_status.append(status)

    def finish(self, summary):
        summary = dict(summary, artifact_status=self.artifact_status)
        self.run.summary.update(summary)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        self.run.finish()

    def alert(self, text):
        with (self.out / "alerts.jsonl").open("a") as handle:
            handle.write(json.dumps(dict(time=time.time(), message=text)) + "\n")
        self.run.alert(
            title="defect_b luminance audit", text=text, level=wandb.AlertLevel.WARN
        )


def system_metrics(device):
    result = {"system/rss_mb": psutil.Process().memory_info().rss / 2**20}
    if device.type == "cuda":
        result["system/peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        for index in (
            [torch.cuda.current_device()]
            if distributed_active()
            else range(torch.cuda.device_count())
        ):
            result[f"system/gpu{index}/peak_allocated_mb"] = (
                torch.cuda.max_memory_allocated(index) / 2**20
            )
            result[f"system/gpu{index}/reserved_mb"] = (
                torch.cuda.memory_reserved(index) / 2**20
            )
            try:
                result[f"system/gpu{index}/util_percent"] = torch.cuda.utilization(
                    index
                )
            except Exception:
                pass
        try:
            result["system/gpu_util_percent"] = torch.cuda.utilization()
        except Exception:
            pass
    elif device.type == "mps":
        result["system/mps_allocated_mb"] = torch.mps.current_allocated_memory() / 2**20
        result["system/mps_driver_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return result


def qualitative_logs(dataset, probs, targets, scores, cfg, canaries, logger):
    extras = {}
    colors = np.array(
        [[255, 80, 70], [70, 220, 100], [70, 140, 255], [255, 210, 60]], np.uint8
    )
    means = scores["dice"].mean(1)
    order = np.argsort(means)

    def overlay(index):
        raw = dataset.raw_image(int(index))
        panels = []
        prediction = postprocess(probs[index], cfg.thresholds, cfg.min_area, cfg.head)
        for masks in (targets[index].astype(bool), prediction):
            rgb = np.repeat(raw[:, :, None], 3, axis=2)
            for c in range(4):
                rgb[masks[c]] = (0.5 * rgb[masks[c]] + 0.5 * colors[c]).astype(np.uint8)
            panels.append(rgb)
        return wandb.Image(
            np.concatenate(panels, axis=0),
            caption=f"{dataset.records[index]['image_id']}: GT top / prediction bottom; dice={means[index]:.4f}; a red, b green, c blue, d yellow",
        )

    extras["qualitative/worst5"] = [overlay(i) for i in order[:5]]
    extras["qualitative/best5"] = [overlay(i) for i in order[-5:]]
    for cls, index in canaries.items():
        if index is not None:
            extras[f"canary/{cls}"] = overlay(index)
    gt_by_class = [[] for _ in range(4)]
    pred_by_class = [[] for _ in range(4)]
    for p, y in tqdm(
        zip(probs, targets),
        total=len(targets),
        desc="W&B area diagnostics",
        unit="image",
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        pred = postprocess(p, cfg.thresholds, cfg.min_area, cfg.head)
        for c in range(4):
            gt_by_class[c].extend(component_areas(y[c])[1].tolist())
            pred_by_class[c].extend(component_areas(pred[c])[1].tolist())
    for c, suffix in enumerate("abcd"):
        table = wandb.Table(
            data=np.column_stack(
                (scores["gt_area"][:, c], scores["pred_area"][:, c])
            ).tolist(),
            columns=["gt_area", "pred_area"],
        )
        extras[f"areas/scatter_{suffix}"] = wandb.plot.scatter(
            table, "gt_area", "pred_area", title=f"{CLASSES[c]} area"
        )
        bins = np.geomspace(1, 128 * 800, 41)
        extras[f"areas/gt_components_{suffix}"] = wandb.Histogram(
            np_histogram=np.histogram(gt_by_class[c], bins=bins)
        )
        extras[f"areas/pred_components_{suffix}"] = wandb.Histogram(
            np_histogram=np.histogram(pred_by_class[c], bins=bins)
        )
    luminances = np.array([dataset.raw_image(i).mean() for i in range(len(dataset))])
    edges = np.quantile(luminances, [0.25, 0.5, 0.75])
    quartiles = np.searchsorted(edges, luminances, side="right")
    pred_b = scores["pred_area"][:, 1] > 0
    gt_b = scores["gt_area"][:, 1] > 0
    rates = []
    for q in range(4):
        group = quartiles == q
        empty = group & ~gt_b
        positive = group & gt_b
        rate = float(pred_b[group].mean()) if group.any() else 0.0
        rates.append(rate)
        extras[f"audit/b_prediction_rate_q{q + 1}"] = rate
        extras[f"audit/b_gt_rate_q{q + 1}"] = (
            float(gt_b[group].mean()) if group.any() else 0.0
        )
        extras[f"audit/b_empty_fp_rate_q{q + 1}"] = (
            float(pred_b[empty].mean()) if empty.any() else 0.0
        )
        extras[f"audit/b_positive_detection_recall_q{q + 1}"] = (
            float(pred_b[positive].mean()) if positive.any() else 0.0
        )
        extras[f"audit/count_q{q + 1}"] = int(group.sum())
        extras[f"audit/b_positive_count_q{q + 1}"] = int(positive.sum())
    if max(rates) - min(rates) > cfg.shortcut_alert_gap:
        logger.alert(
            f"Prediction quartile gap={max(rates) - min(rates):.3f}. Inspect conditional FP/recall and GT prevalence; this alone does not establish shortcut learning."
        )
    epochs = [row["epoch"] for row in logger.history]
    if epochs:
        extras["curves/dice_per_class"] = wandb.plot.line_series(
            xs=epochs,
            ys=[[row[f"val/dice_{s}"] for row in logger.history] for s in "abcd"],
            keys=list(CLASSES),
            title="Per-class validation Dice",
            xname="epoch",
        )
        extras["curves/loss_per_class"] = wandb.plot.line_series(
            xs=epochs,
            ys=[
                [
                    row[f"train/loss_bce_{s}"] + row[f"train/loss_dice_{s}"]
                    for row in logger.history
                ]
                for s in "abcd"
            ],
            keys=list(CLASSES),
            title="Per-class BCE/CE + Dice (unweighted diagnostic)",
            xname="epoch",
        )
    return extras
