# evaluate.py
import os
import json

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet


def extract_keypoints_from_heatmaps(heatmaps):
    """
    Extract (x, y) coordinates from heatmaps.

    Args:
        heatmaps: Tensor of shape [batch, num_keypoints, H, W]

    Returns:
        coords: Tensor of shape [batch, num_keypoints, 2] (x, y) in heatmap coordinates
    """
    B, K, H, W = heatmaps.shape
    heatmaps_flat = heatmaps.view(B, K, -1)
    idx = torch.argmax(heatmaps_flat, dim=-1)  # [B, K]

    idx_y = idx // W
    idx_x = idx % W
    coords = torch.stack([idx_x, idx_y], dim=-1).float()  # [B, K, 2]
    return coords


def _compute_normalization_lengths(ground_truths, normalize_by='bbox'):
    if isinstance(ground_truths, torch.Tensor):
        gts = ground_truths.cpu().numpy()
    else:
        gts = np.asarray(ground_truths)

    N, K, _ = gts.shape
    norms = np.zeros(N, dtype=np.float32)

    for i in range(N):
        kp = gts[i]
        xs = kp[:, 0]
        ys = kp[:, 1]

        if normalize_by == 'bbox':
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()
            diag = np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2)
            norms[i] = diag if diag > 0 else 1.0
        elif normalize_by == 'torso':
            # keypoint_names: [head, left_hand, right_hand, left_foot, right_foot]
            head = kp[0]
            left_foot = kp[3]
            right_foot = kp[4]
            feet_center = 0.5 * (left_foot + right_foot)
            torso_len = np.linalg.norm(head - feet_center)
            norms[i] = torso_len if torso_len > 0 else 1.0
        else:
            raise ValueError(f"Unsupported normalize_by: {normalize_by}")

    return norms


def compute_pck(predictions, ground_truths, thresholds, normalize_by='bbox'):
    if isinstance(predictions, torch.Tensor):
        preds = predictions.cpu().numpy()
    else:
        preds = np.asarray(predictions)

    if isinstance(ground_truths, torch.Tensor):
        gts = ground_truths.cpu().numpy()
    else:
        gts = np.asarray(ground_truths)

    assert preds.shape == gts.shape

    N, K, _ = preds.shape
    norms = _compute_normalization_lengths(gts, normalize_by=normalize_by)  # [N]
    dists = np.linalg.norm(preds - gts, axis=-1)  # [N, K]

    pck_values = {}
    for thr in thresholds:
        allowed = thr * norms[:, None]          # [N, 1]
        correct = (dists <= allowed).astype(np.float32)
        pck = correct.sum() / (N * K)
        pck_values[thr] = float(pck)
    return pck_values


def plot_pck_curves(pck_heatmap, pck_regression, save_path):
    thrs = sorted(set(pck_heatmap.keys()) | set(pck_regression.keys()))
    y_h = [pck_heatmap.get(t, np.nan) for t in thrs]
    y_r = [pck_regression.get(t, np.nan) for t in thrs]

    plt.figure()
    plt.plot(thrs, y_h, marker='o', label='Heatmap-based')
    plt.plot(thrs, y_r, marker='s', label='Regression-based')
    plt.xlabel('Threshold (fraction of normalization)')
    plt.ylabel('PCK')
    plt.title('PCK Curves Comparison')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"PCK curves saved to {save_path}")


def visualize_predictions(image, pred_keypoints, gt_keypoints, save_path):
    if isinstance(image, torch.Tensor):
        img = image.squeeze().cpu().numpy()
    else:
        img = np.asarray(image)

    if isinstance(pred_keypoints, torch.Tensor):
        pred = pred_keypoints.cpu().numpy()
    else:
        pred = np.asarray(pred_keypoints)

    if isinstance(gt_keypoints, torch.Tensor):
        gt = gt_keypoints.cpu().numpy()
    else:
        gt = np.asarray(gt_keypoints)

    plt.figure()
    plt.imshow(img, cmap='gray', vmin=0.0, vmax=1.0)
    plt.axis('off')

    plt.scatter(gt[:, 0], gt[:, 1], s=30, marker='o',
                edgecolors='g', facecolors='none', label='GT')
    plt.scatter(pred[:, 0], pred[:, 1], s=30, marker='x',
                c='r', label='Pred')

    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Prediction visualization saved to {save_path}")


def evaluate_models():
    # 路径可以根据你自己的结构改
    results_dir = "results"
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    image_dir = "./datasets/keypoints/val"   # 如果有 test，可以换成 test
    ann_path  = "./datasets/keypoints/val_annotations.json"

    # 用 regression 形式的 dataset，这样直接拿到 GT 坐标（归一化）
    dataset = KeypointDataset(
        image_dir=image_dir,
        annotation_file=ann_path,
        output_type='regression'
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型
    heatmap_model = HeatmapNet(num_keypoints=5)
    regression_model = RegressionNet(num_keypoints=5)

    heatmap_model.load_state_dict(torch.load(os.path.join(results_dir, "heatmap_model.pth"), map_location=device))
    regression_model.load_state_dict(torch.load(os.path.join(results_dir, "regression_model.pth"), map_location=device))

    heatmap_model.to(device).eval()
    regression_model.to(device).eval()

    all_gt_img  = []
    all_pred_hm = []
    all_pred_reg = []

    image_size = 128
    heatmap_size = 64

    with torch.no_grad():
        for images, targets_norm in loader:
            images = images.to(device)                 # [B, 1, 128, 128]
            targets_norm = targets_norm.to(device)     # [B, 10]
            B = images.size(0)

            # GT 坐标（image space）
            gt_coords = targets_norm.view(B, 5, 2) * image_size  # [B, 5, 2]

            # Heatmap model
            hm = heatmap_model(images)                 # [B, 5, 64, 64]
            coords_hm = extract_keypoints_from_heatmaps(hm)      # [B, 5, 2] in heatmap coords
            coords_hm_img = coords_hm * (image_size / heatmap_size)

            # Regression model
            preds_reg_norm = regression_model(images)            # [B, 10]
            preds_reg_img = preds_reg_norm.view(B, 5, 2) * image_size

            all_gt_img.append(gt_coords.cpu())
            all_pred_hm.append(coords_hm_img.cpu())
            all_pred_reg.append(preds_reg_img.cpu())

    all_gt_img  = torch.cat(all_gt_img, dim=0)   # [N, 5, 2]
    all_pred_hm = torch.cat(all_pred_hm, dim=0)  # [N, 5, 2]
    all_pred_reg = torch.cat(all_pred_reg, dim=0)

    thresholds = [0.05, 0.1, 0.15, 0.2]

    pck_heatmap = compute_pck(all_pred_hm, all_gt_img, thresholds, normalize_by='bbox')
    pck_regression = compute_pck(all_pred_reg, all_gt_img, thresholds, normalize_by='bbox')

    print("PCK (Heatmap):", pck_heatmap)
    print("PCK (Regression):", pck_regression)

    with open(os.path.join(results_dir, "pck_results.json"), "w") as f:
        json.dump({"heatmap": pck_heatmap, "regression": pck_regression}, f, indent=2)

    plot_pck_curves(
        pck_heatmap,
        pck_regression,
        save_path=os.path.join(vis_dir, "pck_curves.png")
    )

    num_vis = min(5, len(dataset))
    for i in range(num_vis):
        img, target_norm = dataset[i]
        gt = target_norm.view(5, 2) * image_size

        with torch.no_grad():
            img_in = img.unsqueeze(0).to(device)
            hm = heatmap_model(img_in)
            coords_hm = extract_keypoints_from_heatmaps(hm)[0] * (image_size / heatmap_size)

            preds_reg_norm = regression_model(img_in)[0]
            preds_reg_img = preds_reg_norm.view(5, 2) * image_size

        # 可视化 heatmap 方法
        save_path_hm = os.path.join(vis_dir, f"sample_{i}_heatmap.png")
        visualize_predictions(img, coords_hm.cpu(), gt, save_path_hm)

        # 可视化 regression 方法
        save_path_reg = os.path.join(vis_dir, f"sample_{i}_regression.png")
        visualize_predictions(img, preds_reg_img.cpu(), gt, save_path_reg)


if __name__ == "__main__":
    evaluate_models()
