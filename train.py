"""
Step 6: Train EfficientNet-B0 on FER2013 (train + validation only).

Phase 1: backbone frozen, train only the new classifier.
Phase 2: unfreeze last feature blocks, fine-tune with a smaller learning rate.
Best checkpoint is chosen by validation macro-F1.
The test set is NOT used anywhere in this script.

Saves:
    experiments/efficientnet_b0/checkpoints/best_model.pth
    experiments/efficientnet_b0/logs/history.csv
    experiments/efficientnet_b0/logs/training.log
    experiments/efficientnet_b0/logs/tensorboard/   (optional viewer)
    reports/loss_curve.png, reports/accuracy_curve.png

Run from the project root:
    python src/train.py
"""

import time

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

# TensorBoard is optional: training works without it
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

from dataset import compute_class_weights, get_dataloaders
from model import create_model, freeze_features, unfreeze_last_blocks
from utils import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    load_config,
    plot_curves,
    set_seed,
    setup_logger,
)


def make_optimizer(model, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def run_epoch(model, loader, criterion, device, phase, optimizer=None, scaler=None, use_amp=False):
    """One pass over a loader. If optimizer is given -> training, else evaluation."""
    training = optimizer is not None
    model.train(training)
    if training and phase == 1:
        model.features.eval()  # keep frozen BatchNorm statistics untouched

    total_loss, all_preds, all_labels = 0.0, [], []
    desc = "train" if training else "val  "

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_preds.extend(outputs.argmax(1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    n = len(all_labels)
    acc = sum(int(p == l) for p, l in zip(all_preds, all_labels)) / n
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / n, acc, macro_f1


def main():
    cfg = load_config()
    t = cfg["train"]
    set_seed(cfg["seed"])
    device = get_device()

    exp_dir = PROJECT_ROOT / "experiments" / cfg["experiment_name"]
    ckpt_dir = exp_dir / "checkpoints"
    log_dir = exp_dir / "logs"
    reports_dir = PROJECT_ROOT / "reports"
    for d in (ckpt_dir, log_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "training.log")
    writer = SummaryWriter(log_dir / "tensorboard") if SummaryWriter else None
    logger.info(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type == "cpu":
        logger.info("WARNING: training on CPU will be very slow. Check your CUDA PyTorch install.")

    # ---------- Data ----------
    loaders, train_df = get_dataloaders(cfg)
    logger.info(f"Train: {len(loaders['train'].dataset)} | Val: {len(loaders['val'].dataset)}")

    # ---------- Model ----------
    model = create_model(cfg["model"]["num_classes"], cfg["model"]["pretrained"], cfg["model"]["dropout"])
    model.to(device)
    freeze_features(model)

    # ---------- Loss ----------
    if t["use_class_weights"]:
        weights = compute_class_weights(train_df).to(device)
        logger.info("Class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(CLASS_NAMES, weights.tolist())))
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    use_amp = bool(t["use_amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    optimizer = make_optimizer(model, t["head_lr"], t["weight_decay"])
    scheduler = None
    total_p, trainable_p = count_parameters(model)
    logger.info(f"Parameters: {total_p:,} total | {trainable_p:,} trainable (phase 1)")

    # ---------- Training loop ----------
    head_epochs, ft_epochs = t["head_epochs"], t["finetune_epochs"]
    total_epochs = head_epochs + ft_epochs
    best_f1, bad_epochs = -1.0, 0
    history = []

    for epoch in range(1, total_epochs + 1):
        phase = 1 if epoch <= head_epochs else 2

        # Switch to fine-tuning
        if epoch == head_epochs + 1:
            unfreeze_last_blocks(model, cfg["model"]["unfreeze_last_blocks"])
            optimizer = make_optimizer(model, t["finetune_lr"], t["weight_decay"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2
            )
            bad_epochs = 0  # early-stopping counter starts fresh in phase 2
            _, trainable_p = count_parameters(model)
            logger.info(f"--- Phase 2: fine-tuning | trainable parameters: {trainable_p:,} ---")

        start = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, loaders["train"], criterion, device, phase,
                                           optimizer, scaler, use_amp)
        va_loss, va_acc, va_f1 = run_epoch(model, loaders["val"], criterion, device, phase,
                                           None, None, use_amp)
        if scheduler is not None:
            scheduler.step(va_f1)

        lr_now = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:02d}/{total_epochs} [phase {phase}] "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | "
            f"lr {lr_now:.2e} | {time.time() - start:.0f}s"
        )

        history.append({
            "epoch": epoch, "phase": phase,
            "train_loss": tr_loss, "train_acc": tr_acc, "train_f1": tr_f1,
            "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1, "lr": lr_now,
        })
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)

        if writer:
            writer.add_scalars("loss", {"train": tr_loss, "val": va_loss}, epoch)
            writer.add_scalars("accuracy", {"train": tr_acc, "val": va_acc}, epoch)
            writer.add_scalar("val/macro_f1", va_f1, epoch)

        # Save best checkpoint (by validation macro-F1)
        if va_f1 > best_f1:
            best_f1, bad_epochs = va_f1, 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": va_f1,
                "val_acc": va_acc,
                "class_names": CLASS_NAMES,
                "img_size": t["img_size"],
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "dropout": cfg["model"]["dropout"],
            }, ckpt_dir / "best_model.pth")
            logger.info(f"    ** new best model saved (val macro-F1 {va_f1:.4f}) **")
        else:
            bad_epochs += 1
            if phase == 2 and bad_epochs >= t["early_stopping_patience"]:
                logger.info(f"Early stopping: no improvement for {bad_epochs} epochs.")
                break

    if writer:
        writer.close()
    plot_curves(pd.DataFrame(history), reports_dir)
    logger.info(f"Training finished. Best val macro-F1: {best_f1:.4f}")
    logger.info(f"Checkpoint: {ckpt_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
