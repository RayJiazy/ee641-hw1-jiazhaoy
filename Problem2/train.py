# train.py
import os
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    num_batches = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            num_batches += 1

    return running_loss / max(num_batches, 1)


def train_heatmap_model(model, train_loader, val_loader,
                        num_epochs=30, save_path='results/heatmap_model.pth',
                        checkpoint_dir='results/checkpoints'):
    """
    Train the heatmap-based model.

    Uses MSE loss between predicted and target heatmaps.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float('inf')
    best_state = None

    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = eval_one_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"[Heatmap] Epoch {epoch:03d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # 保存中间 checkpoint（比如每 10 轮，方便做“不同训练阶段的 heatmap”可视化）
        if epoch % 10 == 0:
            ckpt_path = os.path.join(checkpoint_dir, f'heatmap_epoch_{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()

    if best_state is not None:
        torch.save(best_state, save_path)
        print(f"Best heatmap model saved to {save_path} (val_loss={best_val_loss:.4f})")

    return history


def train_regression_model(model, train_loader, val_loader,
                           num_epochs=30, save_path='results/regression_model.pth',
                           checkpoint_dir='results/checkpoints'):
    """
    Train the direct regression model.

    Uses MSE loss between predicted and target coordinates.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float('inf')
    best_state = None

    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = eval_one_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"[Regress] Epoch {epoch:03d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # checkpoint 可选
        if epoch % 10 == 0:
            ckpt_path = os.path.join(checkpoint_dir, f'regression_epoch_{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()

    if best_state is not None:
        torch.save(best_state, save_path)
        print(f"Best regression model saved to {save_path} (val_loss={best_val_loss:.4f})")

    return history


def main():
    train_image_dir = "./datasets/keypoints/train"
    val_image_dir   = "./datasets/keypoints/val"

    train_ann_path = "./datasets/keypoints/train_annotations.json"
    val_ann_path   = "./datasets/keypoints/val_annotations.json"

    batch_size = 32
    num_epochs = 30

    results_dir = "results"
    vis_dir = os.path.join(results_dir, "visualizations")
    ckpt_dir = os.path.join(results_dir, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    train_dataset_hm = KeypointDataset(
        image_dir=train_image_dir,
        annotation_file=train_ann_path,
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )

    val_dataset_hm = KeypointDataset(
        image_dir=val_image_dir,
        annotation_file=val_ann_path,
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )

    train_loader_hm = DataLoader(train_dataset_hm, batch_size=batch_size, shuffle=True)
    val_loader_hm = DataLoader(val_dataset_hm, batch_size=batch_size, shuffle=False)

    heatmap_model = HeatmapNet(num_keypoints=5)
    history_heatmap = train_heatmap_model(
        heatmap_model,
        train_loader_hm,
        val_loader_hm,
        num_epochs=num_epochs,
        save_path=os.path.join(results_dir, 'heatmap_model.pth'),
        checkpoint_dir=ckpt_dir
    )

    train_dataset_reg = KeypointDataset(
        image_dir=train_image_dir,
        annotation_file=train_ann_path,
        output_type='regression'
    )

    val_dataset_reg = KeypointDataset(
        image_dir=val_image_dir,
        annotation_file=val_ann_path,
        output_type='regression'
    )

    train_loader_reg = DataLoader(train_dataset_reg, batch_size=batch_size, shuffle=True)
    val_loader_reg = DataLoader(val_dataset_reg, batch_size=batch_size, shuffle=False)

    regression_model = RegressionNet(num_keypoints=5)
    history_regression = train_regression_model(
        regression_model,
        train_loader_reg,
        val_loader_reg,
        num_epochs=num_epochs,
        save_path=os.path.join(results_dir, 'regression_model.pth'),
        checkpoint_dir=ckpt_dir
    )

    log = {
        "heatmap": history_heatmap,
        "regression": history_regression
    }

    log_path = os.path.join(results_dir, 'training_log.json')
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)

    print(f"Training logs saved to {log_path}")


if __name__ == '__main__':
    main()
