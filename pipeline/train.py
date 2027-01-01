"""
DIPCYT-X40s — Training Pipeline
================================
  * Single GPU, CPU, or multi-GPU DistributedDataParallel (launch with torchrun).
  * AMP (float16/bfloat16) with GradScaler, gradient accumulation.
  * Warm-up + cosine schedule; lower learning rate for the pretrained backbone.
  * Resumable: last.pth holds the full training state (use --resume auto).
  * Optional wall-clock budget (train.max_hours) for session-limited machines.
  * Exponential moving average of the weights; a new run can start from an earlier model.
  * Best model selected by validation F1 at its best confidence threshold.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm

from .config import Config, HardwareConfig, TrainConfig
from .dataset import build_loaders, polygon_collate_fn
from .eval import evaluate_model
from .losses import PolygonHungarianLoss
from .model import FullModel


class PipelineLogger:
    """Logs messages simultaneously to stdout and a persistent file."""
    def __init__(self, log_path: Optional[str | Path] = None):
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str, console: bool = True) -> None:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {msg}"
        if console:
            try:
                print(formatted)
            except UnicodeEncodeError:
                safe_str = formatted.encode("ascii", errors="replace").decode("ascii")
                print(safe_str)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(formatted + "\n")
            except Exception:
                pass


def probe_vram_and_batch_size(
    model: nn.Module,
    cfg: Config,
    device: torch.device,
    logger: PipelineLogger,
) -> Tuple[int, int]:
    """
    Tests synthetic forward+backward passes on candidate micro-batch sizes
    [1, 2, 4, 8, 16, 32] on GPU. Backs off 20% to prevent mid-training OOMs.
    Returns (safe_micro_batch_size, gradient_accumulation_steps).
    """
    if device.type != "cuda":
        logger.log("  [VRAM Probe] Device is CPU. Using batch_size=2, accum_steps=4.")
        return 2, 4

    target_effective = cfg.hardware.target_effective_batch_size
    candidates = [1, 2, 4, 8, 16, 32]
    max_safe = 1

    logger.log("  [VRAM Probe] Probing single-GPU memory capacity...")
    torch.cuda.empty_cache()

    criterion = PolygonHungarianLoss(loss_cfg=cfg.loss, matcher_cfg=cfg.matcher)
    use_amp = cfg.hardware.use_amp
    amp_dtype = torch.bfloat16 if cfg.hardware.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported() else torch.float16

    for bs in candidates:
        try:
            torch.cuda.empty_cache()
            dummy_imgs = torch.randn(bs, 3, cfg.model.img_size, cfg.model.img_size, device=device)
            dummy_targets = []
            for _ in range(bs):
                polys = torch.rand(16, cfg.model.num_points, 2, device=device)
                vmask = torch.ones(16, dtype=torch.bool, device=device)
                pmask = torch.ones(16, cfg.model.num_points, dtype=torch.bool, device=device)
                lbls  = torch.ones(16, dtype=torch.long, device=device)
                dummy_targets.append({
                    "polygons": polys,
                    "valid_mask": vmask,
                    "point_mask": pmask,
                    "labels": lbls,
                })

            model.train()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(dummy_imgs)
                loss = criterion(out, dummy_targets)
            loss.backward()

            model.zero_grad(set_to_none=True)
            del dummy_imgs, dummy_targets, out, loss
            torch.cuda.empty_cache()

            max_safe = bs
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            logger.log(f"  [VRAM Probe] Micro-batch={bs} failed (OOM).")
            torch.cuda.empty_cache()
            break

    margin = cfg.hardware.vram_safety_margin
    backed_off = max(1, int(max_safe * (1.0 - margin)))
    final_micro_bs = backed_off
    accum_steps = max(1, target_effective // final_micro_bs)

    vram_alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
    vram_total = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)

    logger.log(f"  [OK] [VRAM Probe Complete] Max feasible micro-batch: {max_safe} | "
               f"Safe micro-batch (20% margin): {final_micro_bs} | "
               f"Grad Accumulation: {accum_steps} | "
               f"Effective Batch: {final_micro_bs * accum_steps} | "
               f"GPU VRAM: {vram_alloc:.1f} MB / {vram_total:.1f} MB")

    return final_micro_bs, accum_steps


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: Config,
    total_steps: int,
) -> Tuple[torch.optim.Optimizer, Optional[Any]]:
    tcfg = cfg.train
    groups = {}
    for name, p in model.named_parameters():
        backbone = name.startswith("backbone.") and not name.startswith("backbone.c3tr.")
        decay = p.ndim > 1 and "query_embed" not in name and "ref_points" not in name
        groups.setdefault((backbone, decay), []).append(p)

    param_groups = [
        {
            "params": params,
            "lr": tcfg.lr * (tcfg.backbone_lr_mult if backbone else 1.0),
            "weight_decay": tcfg.weight_decay if decay else 0.0,
            "is_backbone": backbone,
        }
        for (backbone, decay), params in groups.items()
    ]

    if tcfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(param_groups, lr=tcfg.lr, momentum=tcfg.sgd_momentum,
                                    nesterov=True)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=tcfg.lr, betas=(0.9, 0.999))

    warmup = min(tcfg.warmup_steps, max(total_steps // 10, 0))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / (warmup + 1)
        progress = min((step - warmup) / max(1, total_steps - warmup), 1.0)
        if tcfg.scheduler == "linear_warmup_decay":
            return max(1e-2, 1.0 - progress)
        return 1e-2 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Optional[Any],
    epoch: int,
    step: int,
    metric: float,
    path: str | Path,
    keep_last_k: int = 3,
    extra: Optional[dict] = None,
) -> None:
    ckpt = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "metric": metric,
        **(extra or {}),
    }
    path = Path(path)
    _atomic_save(ckpt, path)

    if keep_last_k > 0:
        epoch_ckpts = sorted(path.parent.glob("epoch_*.pth"), key=lambda p: p.stat().st_mtime)
        for old in epoch_ckpts[:-keep_last_k]:
            old.unlink(missing_ok=True)


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    path: str | Path = "checkpoint_best.pth",
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, int, float]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    for obj, key in ((optimizer, "optimizer_state_dict"), (scheduler, "scheduler_state_dict"),
                     (scaler, "scaler_state_dict")):
        if obj is not None and ckpt.get(key):
            obj.load_state_dict(ckpt[key])
    model.to(device)
    return ckpt.get("epoch", 0), ckpt.get("step", 0), ckpt.get("metric", 0.0)


class ModelEMA:
    """Exponential moving average of the weights, used for validation and best_model.pth."""
    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000))   # follow closely at first
        source = model.state_dict()
        pairs = [(v, source[k]) for k, v in self.module.state_dict().items()
                 if v.dtype.is_floating_point]
        torch._foreach_lerp_([a for a, _ in pairs], [b for _, b in pairs], 1.0 - d)


def initialise_from(model: FullModel, path: str | Path, log=print) -> None:
    """Starts a new run from an earlier model: copies every tensor whose shape still fits.
    The backbone is only copied if it has the same size."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old_variant = ckpt.get("config", {}).get("model", {}).get("backbone_variant", "s")
    same_backbone = old_variant == model.cfg.backbone_variant
    target = model.state_dict()
    used = {k: v for k, v in ckpt["model_state_dict"].items()
            if k in target and target[k].shape == v.shape
            and (same_backbone or not k.startswith("backbone."))}
    if len(used) < len(target) // 4:
        raise ValueError(f"{path} does not fit this model: only {len(used)}/{len(target)} tensors match")
    model.load_state_dict(used, strict=False)
    log(f"[OK] Initialised {len(used)}/{len(target)} tensors from {path}"
        + ("" if same_backbone else f" (backbone stays pretrained YOLOv5{model.cfg.backbone_variant})"))


def _run_name(path: str | Path) -> str:
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return state.get("config", {}).get("train", {}).get("run_name", "")


def checkpoint_epoch(path: str | Path) -> int:
    """Number of completed epochs in a checkpoint (memory-mapped, so tensors are not read)."""
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["epoch"] + 1


def _find_resume_checkpoint(cfg: Config) -> Optional[Path]:
    """last.pth from this session, else the most advanced one under train.resume_search_dir."""
    local = Path(cfg.train.checkpoint_dir) / "last.pth"
    if local.exists():
        return local
    root = cfg.train.resume_search_dir
    if root and Path(root).exists():
        found = [p for p in Path(root).rglob("last.pth") if _run_name(p) == cfg.train.run_name]
        if found:
            return max(found, key=checkpoint_epoch)
    return None


def _amp_dtype(cfg: Config) -> torch.dtype:
    if cfg.hardware.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[Any],
    device: torch.device,
    cfg: Config,
    logger: PipelineLogger,
    epoch_idx: int = 0,
    accum_steps: int = 1,
    ema: Optional[ModelEMA] = None,
) -> float:
    model.train()
    total_loss, valid_batches, bad_batches = 0.0, 0, 0
    use_amp = cfg.hardware.use_amp and device.type == "cuda"
    is_main = int(os.environ.get("RANK", 0)) == 0
    steps_per_epoch = len(loader) // accum_steps

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=len(loader), desc=f"Epoch {epoch_idx+1:02d}", leave=False,
                disable=not is_main, mininterval=10)
    t0 = time.time()

    for batch_idx, (images, targets) in enumerate(loader):
        if batch_idx >= steps_per_epoch * accum_steps:
            break
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=_amp_dtype(cfg)):
            outputs = model(images)
        loss = criterion(outputs, targets)

        # A non-finite loss still runs backward (skipping it would deadlock multi-GPU
        # training); the resulting non-finite gradients make the optimizer step be skipped.
        loss_val = float(loss.detach())
        if math.isfinite(loss_val):
            total_loss += loss_val
            valid_batches += 1
        else:
            bad_batches += 1

        scaled = loss / accum_steps
        (scaler.scale(scaled) if scaler else scaled).backward()

        if (batch_idx + 1) % accum_steps == 0:
            if scaler:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.train.grad_clip if cfg.train.grad_clip > 0 else 1e9)
            stepped = True
            if scaler:
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= before
            elif torch.isfinite(norm):
                optimizer.step()
            if scheduler is not None and stepped:
                scheduler.step()
            if ema is not None and stepped:
                ema.update(getattr(model, "module", model))
            optimizer.zero_grad(set_to_none=True)

        pbar.update(1)
        if (batch_idx + 1) % cfg.hardware.log_every_n_steps == 0 and is_main:
            coord, conf, pos, neg = criterion.get_log()
            criterion.reset_log()
            vram = (f" | peak VRAM {torch.cuda.max_memory_allocated(device)/2**30:.1f}GB"
                    if device.type == "cuda" else "")
            rate = (time.time() - t0) / (batch_idx + 1)
            logger.log(
                f"Epoch {epoch_idx+1:02d} [{batch_idx+1}/{len(loader)}] loss {loss_val:.3f} | "
                f"coord {coord:.4f} conf {conf:.3f} p+ {pos:.2f} p- {neg:.3f} | "
                f"lr {max(g['lr'] for g in optimizer.param_groups):.2e} | {rate:.2f}s/it{vram}")

    pbar.close()
    if bad_batches:
        logger.log(f"  [WARNING] {bad_batches} batches with non-finite loss in epoch {epoch_idx+1}")
    if valid_batches == 0:
        raise RuntimeError("Every batch produced a non-finite loss; stopping.")
    return total_loss / valid_batches


def _setup_distributed() -> Tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        # validation runs on rank 0 only; the others wait for it
        torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
        return rank, world, torch.device("cuda", local)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_pipeline(
    cfg: Config,
    resume_path: Optional[str | Path] = None,
) -> FullModel:
    """Trains, validates every epoch and keeps last.pth / best_model.pth."""
    start_time = time.time()
    rank, world, device = _setup_distributed()
    is_main = rank == 0
    logger = PipelineLogger(cfg.hardware.log_file if is_main else None)
    if not is_main:
        logger.log = lambda *a, **k: None

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    random.seed(cfg.train.seed)
    logger.log(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}"
               f" × {world}")

    if str(resume_path) == "auto":
        resume_path = _find_resume_checkpoint(cfg)
        logger.log(f"Auto-resume: {resume_path or 'no checkpoint found, starting fresh'}")

    if world > 1 and not is_main:
        torch.distributed.barrier()          # rank 0 downloads weights / builds caches first
    model = FullModel(cfg.model, load_pretrained=not resume_path)
    if cfg.train.init_from and not resume_path:
        initialise_from(model, cfg.train.init_from, logger.log)
    model = model.to(device)
    train_loader, val_loader, _, _ = build_loaders(cfg, rank=rank, world_size=world)
    if world > 1 and is_main:
        torch.distributed.barrier()

    criterion = PolygonHungarianLoss(loss_cfg=cfg.loss, matcher_cfg=cfg.matcher)

    if cfg.hardware.auto_probe_vram and device.type == "cuda" and world == 1:
        micro_bs, accum_steps = probe_vram_and_batch_size(model, cfg, device, logger)
        cfg.hardware.micro_batch_size = micro_bs
        cfg.hardware.gradient_accumulation_steps = accum_steps
        train_loader, val_loader, _, _ = build_loaders(cfg)
    else:
        micro_bs = cfg.hardware.micro_batch_size
        accum_steps = cfg.hardware.gradient_accumulation_steps

    steps_per_epoch = len(train_loader) // accum_steps
    if steps_per_epoch == 0:
        raise ValueError("Training set is smaller than one effective batch.")
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, cfg, steps_per_epoch * cfg.train.num_epochs)
    use_amp = cfg.hardware.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp and _amp_dtype(cfg) == torch.float16 else None

    ema = ModelEMA(model, cfg.train.ema_decay) if is_main and cfg.train.ema_decay > 0 else None

    start_epoch, best_f1, last_duration = 0, -1.0, 0.0
    if resume_path:
        path = Path(resume_path)
        epoch, step, _ = load_checkpoint(model, optimizer, scheduler, scaler, path=path, device=device)
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        start_epoch = epoch + 1
        # the LR schedule is a function of the step count, so both must stay the same
        old_epochs = state.get("config", {}).get("train", {}).get("num_epochs", cfg.train.num_epochs)
        if old_epochs != cfg.train.num_epochs or step != start_epoch * steps_per_epoch:
            raise ValueError(
                f"{path} was trained with num_epochs={old_epochs} and {step // start_epoch} steps/epoch, "
                f"but this run has num_epochs={cfg.train.num_epochs} and {steps_per_epoch} steps/epoch. "
                f"Use the same num_epochs, batch size and number of GPUs.")
        # otherwise every session would repeat the first epochs' shuffling and augmentation
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(cfg.train.seed + rank + 1000 * start_epoch)
        best_f1 = state.get("best_f1", state.get("metric", -1.0))
        last_duration = state.get("epoch_seconds", 0.0)
        if ema is not None:
            ema.module.load_state_dict(state.get("ema_state_dict") or state["model_state_dict"])
            ema.updates = state.get("ema_updates", 0)
        previous_best = path.parent / "best_model.pth"
        target = Path(cfg.train.checkpoint_dir) / "best_model.pth"
        if is_main and previous_best.exists() and previous_best.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(previous_best, target)
        old_history = path.parent / "history.csv"
        new_history = Path(cfg.train.checkpoint_dir) / "history.csv"
        if is_main and old_history.exists() and not new_history.exists():
            new_history.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_history, new_history)
        logger.log(f"[OK] Resumed from {path}: next epoch {start_epoch+1}, best F1 {best_f1:.4f}")

    wrapped = model
    if world > 1:
        wrapped = DistributedDataParallel(model, device_ids=[device.index],
                                          broadcast_buffers=False)

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    logger.log("=" * 60)
    logger.log(f"Epochs {start_epoch+1}..{cfg.train.num_epochs} | batch {micro_bs} × {world} GPU "
               f"× accum {accum_steps} = {micro_bs * world * accum_steps} | "
               f"{steps_per_epoch} optimizer steps/epoch")
    logger.log(f"LR {cfg.train.lr:.1e} (backbone ×{cfg.train.backbone_lr_mult}) | AMP {use_amp}")
    logger.log(f"Train images {len(train_loader.dataset):,} | Val images {len(val_loader.dataset):,}")
    logger.log("=" * 60)

    for epoch in range(start_epoch, cfg.train.num_epochs):
        if cfg.train.max_hours > 0:
            elapsed = time.time() - start_time
            if elapsed + 1.1 * last_duration > cfg.train.max_hours * 3600:
                logger.log(f"Time budget of {cfg.train.max_hours}h reached after {elapsed/3600:.1f}h. "
                           f"Re-run with --resume auto to continue.")
                break
        epoch_start = time.time()
        if train_loader.sampler is not None and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        # frozen = zero learning rate, which keeps DDP's parameter set unchanged
        if epoch < cfg.train.backbone_unfreeze_epoch:
            frozen_lrs = []
            for i, g in enumerate(optimizer.param_groups):
                if g["is_backbone"]:
                    g["lr"] = 0.0
                    frozen_lrs.append(i)
            scheduler_base = list(scheduler.base_lrs)
            for i in frozen_lrs:
                scheduler.base_lrs[i] = 0.0
        else:
            scheduler_base = None

        epoch_loss = train_one_epoch(
            model=wrapped, loader=train_loader, criterion=criterion, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, device=device, cfg=cfg, logger=logger,
            epoch_idx=epoch, accum_steps=accum_steps, ema=ema,
        )
        if scheduler_base is not None:
            scheduler.base_lrs = scheduler_base

        if is_main:
            eval_model = ema.module if ema is not None else model
            metrics = evaluate_model(eval_model, val_loader, device)
            f1 = metrics["f1"]
            improved = f1 > best_f1
            best_f1 = max(best_f1, f1)
            last_duration = time.time() - epoch_start
            logger.log(
                f"Epoch {epoch+1:02d}/{cfg.train.num_epochs} | loss {epoch_loss:.3f} | "
                f"val P {metrics['precision']:.4f} R {metrics['recall']:.4f} F1 {f1:.4f} "
                f"@conf {metrics['threshold']:.2f} | area F1 {metrics['area_f1']:.4f} | "
                f"{last_duration/60:.1f} min")
            hours_left = (cfg.train.num_epochs - epoch - 1) * last_duration / 3600
            sessions = (f" (~{math.ceil(hours_left / cfg.train.max_hours)} more session(s) of "
                        f"{cfg.train.max_hours:.1f}h, including the rest of this one)"
                        if cfg.train.max_hours > 0 and hours_left > 0 else "")
            logger.log(f"  Training time left: ~{hours_left:.1f}h{sessions}")

            history = ckpt_dir / "history.csv"
            history.parent.mkdir(parents=True, exist_ok=True)
            write_header = not history.exists()
            with open(history, "a", encoding="utf-8") as f:
                if write_header:
                    f.write("epoch,loss,precision,recall,f1,threshold,area_f1\n")
                f.write(f"{epoch+1},{epoch_loss:.5f},{metrics['precision']:.5f},"
                        f"{metrics['recall']:.5f},{f1:.5f},{metrics['threshold']:.2f},"
                        f"{metrics['area_f1']:.5f}\n")

            extra = {"best_f1": best_f1, "threshold": metrics["threshold"],
                     "config": cfg.to_dict(), "epoch_seconds": last_duration}
            step = (epoch + 1) * steps_per_epoch
            if (epoch + 1) % cfg.train.save_every_epoch == 0:
                save_checkpoint(model, optimizer, scheduler, scaler, epoch, step, f1,
                                ckpt_dir / "last.pth", keep_last_k=0, extra={
                                    **extra,
                                    "ema_state_dict": ema.module.state_dict() if ema else None,
                                    "ema_updates": ema.updates if ema else 0})
            if improved:
                save_checkpoint(eval_model, None, None, None, epoch, step, f1,
                                ckpt_dir / "best_model.pth", keep_last_k=0, extra=extra)
                logger.log(f"  [BEST] saved (val F1 {f1:.4f})")

        if world > 1:
            shared = torch.tensor([last_duration], device=device)
            torch.distributed.broadcast(shared, src=0)
            last_duration = float(shared)

    logger.log(f"Done. Best validation F1: {best_f1:.4f}")
    if world > 1:
        torch.distributed.destroy_process_group()
    return model


def run_proxy_trial(
    cfg: Config,
    device: Optional[torch.device] = None,
    trial: Optional[Any] = None,
) -> float:
    """
    Fast trial proxy: overfit on N=10 fixed images for 800 iterations.
    Employs AMP, OOM recovery, and Optuna intermediate report/pruning.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    random.seed(cfg.train.seed)

    model = FullModel(cfg.model)
    if cfg.train.init_from:
        initialise_from(model, cfg.train.init_from)
    model = model.to(device)
    criterion = PolygonHungarianLoss(loss_cfg=cfg.loss, matcher_cfg=cfg.matcher)

    from .dataset import COCOTextAnnotationStore, COCOTextDataset
    ann_store = COCOTextAnnotationStore(cfg.data.ann_file)
    train_ids, _, _ = ann_store.get_splits(seed=cfg.train.seed)

    def has_target(img_id: str) -> bool:
        info = ann_store.imgs[img_id]
        return any(a["legible"] and max(a["bbox"][2] / info["width"], a["bbox"][3] / info["height"])
                   * cfg.model.img_size >= 2 * cfg.data.min_box_pixels
                   for a in ann_store.img_to_anns[img_id])

    proxy_ids = [i for i in train_ids if has_target(i)][:cfg.train.proxy_num_images]
    val_proxy_ids = proxy_ids   # overfit test: score on the images being fitted

    proxy_train_dataset = COCOTextDataset(
        img_ids=proxy_ids,
        ann_store=ann_store,
        img_dir=cfg.data.img_dir,
        img_size=cfg.model.img_size,
        num_points=cfg.model.num_points,
        max_targets=cfg.data.max_targets,
        augment=False,
        min_poly_area=cfg.data.min_poly_area,
        min_box_pixels=cfg.data.min_box_pixels,
    )
    val_proxy_dataset = COCOTextDataset(
        img_ids=val_proxy_ids,
        ann_store=ann_store,
        img_dir=cfg.data.img_dir,
        img_size=cfg.model.img_size,
        num_points=cfg.model.num_points,
        max_targets=cfg.data.max_targets,
        augment=False,
        min_poly_area=cfg.data.min_poly_area,
        min_box_pixels=cfg.data.min_box_pixels,
    )

    bs = min(cfg.hardware.micro_batch_size, len(proxy_ids))
    proxy_loader = DataLoader(
        proxy_train_dataset,
        batch_size=bs,
        shuffle=True,
        collate_fn=polygon_collate_fn,
    )
    val_loader = DataLoader(
        val_proxy_dataset,
        batch_size=bs,
        shuffle=False,
        collate_fn=polygon_collate_fn,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(
        model, cfg, total_steps=cfg.train.proxy_num_iters
    )

    use_amp = cfg.hardware.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    num_iters = cfg.train.proxy_num_iters
    log_every = cfg.train.proxy_log_every
    iter_loader = iter(proxy_loader)

    for it in range(1, num_iters + 1):
        model.train()
        try:
            images, targets = next(iter_loader)
        except StopIteration:
            iter_loader = iter(proxy_loader)
            images, targets = next(iter_loader)

        try:
            images = images.to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, targets)

            loss_val = float(loss.detach())
            if math.isnan(loss_val) or math.isinf(loss_val):
                return 0.0

            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                if cfg.train.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()

            if scheduler is not None:
                scheduler.step()

        except (torch.cuda.OutOfMemoryError, RuntimeError):
            torch.cuda.empty_cache()
            return 0.0

        if it % log_every == 0 or it == num_iters:
            val_metrics = evaluate_model(model, val_loader, device)
            f1 = val_metrics["f1"]
            print(f"  iter {it}/{num_iters} loss {loss_val:.3f} | P {val_metrics['precision']:.3f} "
                  f"R {val_metrics['recall']:.3f} F1 {f1:.3f} @conf {val_metrics['threshold']:.2f}")
            if trial is None and f1 >= 0.95:
                break                       # memorised: nothing more to prove
            if trial is not None:
                trial.report(f1, step=it)
                if trial.should_prune():
                    import optuna
                    raise optuna.TrialPruned()

    final_metrics = evaluate_model(model, val_loader, device)
    return float(final_metrics["f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DIPCYT-X40s Production Training")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path, or 'auto'")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    train_pipeline(cfg, resume_path=args.resume)
