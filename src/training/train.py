"""PyTorch training, validation, mixed precision, early stopping, and inference pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.evaluation.metrics import compute_classification_metrics
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import build_loss_fn
from src.training.sampling import build_weighted_sampler
from src.utils.reproducibility import get_optimal_num_workers


@dataclass
class TrainingResult:
    """Outputs of a completed or resumed neural network experiment."""

    experiment_tag: str
    best_epoch: int
    best_val_macro_f1: float
    best_checkpoint_path: Path
    last_checkpoint_path: Path
    history: List[Dict[str, Any]]
    val_metrics: Dict[str, Any]


def _move_batch_to_device(
    batch: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, torch.Tensor]:
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Dict[str, Any],
) -> Tuple[Optional[Any], str]:
    sched_type = str(train_cfg.get("scheduler", "cosine")).lower()
    epochs = int(train_cfg.get("epochs", 40))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    base_lr = float(train_cfg.get("learning_rate", 1e-3))

    if sched_type == "cosine":
        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            progress = (epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
            min_ratio = min_lr / max(base_lr, 1e-12)
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda), "epoch"

    if sched_type == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=min_lr
        )
        return sched, "metric"

    return None, "none"


def make_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Optional[Dataset],
    train_labels: np.ndarray,
    num_classes: int,
    config: Dict[str, Any],
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Construct optimized DataLoaders with optional train-only WeightedRandomSampler."""
    train_cfg = config.get("training", {})
    imb_cfg = config.get("imbalance", {})

    batch_size = int(train_cfg.get("batch_size", 256))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 512))
    num_workers = get_optimal_num_workers(int(train_cfg.get("num_workers", 2)))
    pin_mem = torch.cuda.is_available()
    persistent = num_workers > 0

    strategy = str(imb_cfg.get("strategy", "weighted_ce")).lower()
    use_sampler = strategy in ("weighted_sampler", "combined_sampler")
    if use_sampler:
        sampler = build_weighted_sampler(
            train_labels,
            num_classes=num_classes,
            power=float(imb_cfg.get("sampler_power", 0.5)),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )

    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent,
        )

    return train_loader, val_loader, test_loader


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return (y_true, y_pred, y_prob, sample_idx)."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    all_true: List[np.ndarray] = []
    all_prob: List[np.ndarray] = []
    all_idx: List[np.ndarray] = []

    for batch in loader:
        batch_dev = _move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(batch_dev)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits.float(), dim=-1)

        all_true.append(batch["label"].numpy())
        all_prob.append(probs.cpu().numpy())
        if "sample_idx" in batch:
            all_idx.append(batch["sample_idx"].numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)
    y_pred = np.argmax(y_prob, axis=1)
    sample_idx = np.concatenate(all_idx, axis=0) if all_idx else np.arange(len(y_true))
    return y_true, y_pred, y_prob, sample_idx


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_labels: np.ndarray,
    class_names: List[str],
    config: Dict[str, Any],
    checkpoints_dir: Path,
    experiment_tag: str,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> TrainingResult:
    """Train a PyTorch model with AMP, AdamW, early stopping on val macro-F1, and resumability."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = config.get("training", {})
    imb_cfg = config.get("imbalance", {})

    epochs = int(train_cfg.get("epochs", 40))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 10))
    save_every = int(train_cfg.get("save_every_epochs", 5))
    resume = bool(train_cfg.get("resume", True))
    use_amp = bool(train_cfg.get("mixed_precision", True)) and (device.type == "cuda")

    model = model.to(device)
    criterion, class_weights = build_loss_fn(
        train_labels=train_labels,
        num_classes=len(class_names),
        imbalance_cfg=imb_cfg,
        device=device,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler, sched_mode = _build_scheduler(optimizer, train_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    exp_ckpt_dir = checkpoints_dir / experiment_tag
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = exp_ckpt_dir / "best_model.pt"
    last_ckpt_path = exp_ckpt_dir / "last_checkpoint.pt"
    history_path = exp_ckpt_dir / "history.json"

    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    history: List[Dict[str, Any]] = []

    if resume and last_ckpt_path.is_file():
        try:
            ckpt = load_checkpoint(
                last_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                map_location=device,
                restore_rng=True,
            )
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_f1 = float(ckpt.get("best_metric", -1.0))
            history = list(ckpt.get("history", []))
            if history:
                best_row = max(history, key=lambda r: r.get("val_macro_f1", -1.0))
                best_epoch = int(best_row["epoch"])
            if verbose:
                print(
                    f"[{experiment_tag}] Resumed from epoch {start_epoch - 1} "
                    f"(best val macro-F1={best_val_f1:.4f} at epoch {best_epoch})"
                )
        except RuntimeError as exc:
            if verbose:
                print(
                    f"[{experiment_tag}] Ignoring incompatible checkpoint ({exc}); starting fresh."
                )
            start_epoch = 1
            best_val_f1 = -1.0
            best_epoch = 0
            history = []

    if verbose and start_epoch <= epochs:
        w_str = (
            [round(float(w), 3) for w in class_weights.cpu().tolist()]
            if class_weights is not None
            else "uniform"
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[{experiment_tag}] Device={device} | AMP={use_amp} | Params={n_params:,} | "
            f"Strategy={imb_cfg.get('strategy', 'weighted_ce')} | Weights={w_str}"
        )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0
        train_preds_list: List[np.ndarray] = []
        train_targets_list: List[np.ndarray] = []

        iterator = tqdm(
            train_loader,
            desc=f"{experiment_tag} Ep {epoch}/{epochs}",
            leave=False,
            disable=not verbose,
        )
        for batch in iterator:
            batch_dev = _move_batch_to_device(batch, device)
            targets = batch_dev["label"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(batch_dev)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{experiment_tag}] Non-finite training loss at epoch {epoch}.")

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_train += bs
            train_preds_list.append(torch.argmax(logits.detach(), dim=-1).cpu().numpy())
            train_targets_list.append(targets.detach().cpu().numpy())

        train_loss = running_loss / max(1, total_train)
        train_y_true = np.concatenate(train_targets_list)
        train_y_pred = np.concatenate(train_preds_list)
        train_metrics = compute_classification_metrics(
            train_y_true, train_y_pred, y_prob=None, class_names=class_names
        )

        # Validation evaluation
        val_loss_sum = 0.0
        val_total = 0
        val_probs_list: List[np.ndarray] = []
        val_targets_list: List[np.ndarray] = []
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                batch_dev = _move_batch_to_device(batch, device)
                targets = batch_dev["label"]
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(batch_dev)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    v_loss = criterion(logits, targets)
                    probs = torch.softmax(logits.float(), dim=-1)
                bs = targets.size(0)
                val_loss_sum += float(v_loss.item()) * bs
                val_total += bs
                val_probs_list.append(probs.cpu().numpy())
                val_targets_list.append(targets.cpu().numpy())

        val_loss = val_loss_sum / max(1, val_total)
        val_y_true = np.concatenate(val_targets_list)
        val_y_prob = np.concatenate(val_probs_list)
        val_y_pred = np.argmax(val_y_prob, axis=1)
        val_metrics = compute_classification_metrics(
            val_y_true, val_y_pred, y_prob=val_y_prob, class_names=class_names
        )

        val_macro_f1 = float(val_metrics["macro_f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        if scheduler is not None:
            if sched_mode == "epoch":
                scheduler.step()
            elif sched_mode == "metric":
                scheduler.step(val_macro_f1)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_accuracy": float(train_metrics["accuracy"]),
            "train_macro_f1": float(train_metrics["macro_f1"]),
            "val_loss": val_loss,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": float(val_metrics["weighted_f1"]),
            "val_mcc": float(val_metrics["mcc"]),
        }
        history.append(row)

        improved = val_macro_f1 > best_val_f1
        if improved:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improve = 0
            save_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_val_f1,
                history=history,
                config=config,
            )
        else:
            epochs_without_improve += 1

        if epoch % save_every == 0 or epoch == epochs or improved:
            save_checkpoint(
                last_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_val_f1,
                history=history,
                config=config,
            )
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if verbose:
            mark = " *" if improved else ""
            print(
                f"[{experiment_tag}] Ep {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
                f"train_loss={train_loss:.4f} train_mF1={row['train_macro_f1']:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={row['val_accuracy']:.4f} "
                f"val_balAcc={row['val_balanced_accuracy']:.4f} val_mF1={val_macro_f1:.4f} "
                f"val_MCC={row['val_mcc']:.4f}{mark}"
            )

        if epochs_without_improve >= patience:
            if verbose:
                print(
                    f"[{experiment_tag}] Early stopping at epoch {epoch} "
                    f"(best val macro-F1={best_val_f1:.4f} at epoch {best_epoch})."
                )
            break

    # Restore best model weights before returning final validation metrics
    if best_ckpt_path.is_file():
        load_checkpoint(best_ckpt_path, model=model, map_location=device)

    vy_t, vy_p, vy_prob, _ = predict_loader(model, val_loader, device=device, use_amp=use_amp)
    best_val_metrics = compute_classification_metrics(
        vy_t, vy_p, y_prob=vy_prob, class_names=class_names
    )

    return TrainingResult(
        experiment_tag=experiment_tag,
        best_epoch=best_epoch,
        best_val_macro_f1=best_val_f1,
        best_checkpoint_path=best_ckpt_path,
        last_checkpoint_path=last_ckpt_path,
        history=history,
        val_metrics=best_val_metrics,
    )
