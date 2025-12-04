# train.py
import os
import json
from typing import List

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ShapeDetectionDataset, transform
from model import MultiScaleDetector
from loss import DetectionLoss


def collate_fn(batch):
    """
    Detection-style collate:
    - images -> [B, 3, H, W]
    - targets -> list of dicts, len = B
    """
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(targets)


def build_anchors_for_model(model, image_size=224):
    device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, image_size, image_size, device=device)
        preds = model(dummy)

    pred_shapes = []
    for p in preds:
        _, _, H, W = p.shape
        pred_shapes.append((H, W))

    anchor_sizes_per_scale = [
        [16.0, 24.0, 32.0],      # scale 0  -> 56x56
        [48.0, 64.0, 96.0],      # scale 1  -> 28x28
        [96.0, 128.0, 192.0],    # scale 2  -> 14x14
    ]

    anchors_per_scale: List[torch.Tensor] = []

    for scale_idx, ((H, W), sizes) in enumerate(zip(pred_shapes, anchor_sizes_per_scale)):
        stride_y = image_size / H
        stride_x = image_size / W

        all_anchors = []
        for iy in range(H):
            cy = (iy + 0.5) * stride_y
            for ix in range(W):
                cx = (ix + 0.5) * stride_x
                for s in sizes:
                    w = float(s)
                    h = float(s)
                    x1 = cx - w / 2.0
                    y1 = cy - h / 2.0
                    x2 = cx + w / 2.0
                    y2 = cy + h / 2.0
                    all_anchors.append([x1, y1, x2, y2])

        anchors_tensor = torch.tensor(all_anchors, dtype=torch.float32, device=device)
        anchors_per_scale.append(anchors_tensor)

    return anchors_per_scale


def train_epoch(model, dataloader, criterion, optimizer, device, anchors):
    """Train for one epoch."""
    model.train()

    running = {
        "loss_total": 0.0,
        "loss_obj": 0.0,
        "loss_cls": 0.0,
        "loss_loc": 0.0,
        "num_samples": 0,
    }

    for images, targets in dataloader:
        images = images.to(device)

        # forward
        preds = model(images)
        loss_dict = criterion(preds, targets, anchors)
        loss_total = loss_dict["loss_total"]

        # backward
        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()

        bs = images.size(0)
        running["loss_total"] += loss_total.item() * bs
        running["loss_obj"] += loss_dict["loss_obj"].item() * bs
        running["loss_cls"] += loss_dict["loss_cls"].item() * bs
        running["loss_loc"] += loss_dict["loss_loc"].item() * bs
        running["num_samples"] += bs

    num = running["num_samples"]
    return {
        "loss_total": running["loss_total"] / num,
        "loss_obj": running["loss_obj"] / num,
        "loss_cls": running["loss_cls"] / num,
        "loss_loc": running["loss_loc"] / num,
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device, anchors):
    """Validate the model."""
    model.eval()

    running = {
        "loss_total": 0.0,
        "loss_obj": 0.0,
        "loss_cls": 0.0,
        "loss_loc": 0.0,
        "num_samples": 0,
    }

    for images, targets in dataloader:
        images = images.to(device)

        preds = model(images)
        loss_dict = criterion(preds, targets, anchors)

        bs = images.size(0)
        running["loss_total"] += loss_dict["loss_total"].item() * bs
        running["loss_obj"] += loss_dict["loss_obj"].item() * bs
        running["loss_cls"] += loss_dict["loss_cls"].item() * bs
        running["loss_loc"] += loss_dict["loss_loc"].item() * bs
        running["num_samples"] += bs

    num = running["num_samples"]
    return {
        "loss_total": running["loss_total"] / num,
        "loss_obj": running["loss_obj"] / num,
        "loss_cls": running["loss_cls"] / num,
        "loss_loc": running["loss_loc"] / num,
    }


def main():
    # =========================
    # 配置
    # =========================
    batch_size = 16
    learning_rate = 0.001
    num_epochs = 50
    num_classes = 3
    image_size = 224

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 结果目录
    results_dir = "results"
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # =========================
    # 数据集 & DataLoader
    # =========================
    train_dataset = ShapeDetectionDataset(
        "./datasets/detection/train/",
        "./datasets/detection/train_annotations.json",
        transform=transform,
    )
    val_dataset = ShapeDetectionDataset(
        "./datasets/detection/val/",
        "./datasets/detection/val_annotations.json",
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
    )


    model = MultiScaleDetector(num_classes=num_classes, num_anchors=3).to(device)
    criterion = DetectionLoss(num_classes=num_classes, image_size=image_size)

    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=5e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-5,
    )

    anchors = build_anchors_for_model(model, image_size=image_size)

    best_val_loss = float("inf")
    best_epoch = -1
    best_model_path = os.path.join(results_dir, "best_model.pth")

    log = {
        "config": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "num_classes": num_classes,
            "num_anchors": 3,
            "image_size": image_size,
            "device": str(device),
            "weight_decay": 5e-4,
            "scheduler": "CosineAnnealingLR",
        },
        "best": {
            "best_val_loss": None,
            "best_epoch": None,
        },
        "epochs": [],
    }

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, anchors)
        val_metrics = validate(model, val_loader, criterion, device, anchors)

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"LR: {current_lr:.6f} "
            f"Train loss: {train_metrics['loss_total']:.4f} "
            f"Val loss: {val_metrics['loss_total']:.4f}"
        )

        log["epochs"].append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "config": log["config"],
                },
                best_model_path,
            )
            print(f"  -> New best model saved to {best_model_path}")

        scheduler.step()

    log["best"]["best_val_loss"] = best_val_loss
    log["best"]["best_epoch"] = best_epoch

    # 写日志
    log_path = os.path.join(results_dir, "training_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"Training log saved to {log_path}")
    print(f"Best val loss: {best_val_loss:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
