# evaluate.py
import os
import json
from typing import List, Dict

import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from dataset import ShapeDetectionDataset, transform
from model import MultiScaleDetector
from train import build_anchors_for_model


# =========================
# Collate & box utilities
# =========================
def collate_fn(batch):
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(targets)


def cxcywh_to_xyxy_torch(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [N,4] (cx, cy, w, h) -> [N,4] (x1, y1, x2, y2)
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return torch.stack([x1, y1, x2, y2], dim=-1)


def xyxy_to_cxcywh_torch(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [N,4] (x1, y1, x2, y2) -> (cx, cy, w, h)
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    x1, y1, x2, y2 = boxes.unbind(-1)
    w = x2 - x1
    h = y2 - y1
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def box_iou(boxes1, boxes2):
    """
    boxes1: [N,4], boxes2: [M,4], xyxy
    return: [N,M]
    """
    if boxes1.size(0) == 0 or boxes2.size(0) == 0:
        return boxes1.new_zeros((boxes1.size(0), boxes2.size(0)))

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * \
            (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * \
            (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-6)


def decode_predictions(
    predictions: List[torch.Tensor],
    anchors: List[torch.Tensor],
    num_classes: int,
    image_size: int = 224,
    conf_threshold: float = 0.5,
    use_nms: bool = True,
    nms_iou_threshold: float = 0.4,
    max_per_image: int = 100,
) -> List[Dict[str, np.ndarray]]:
    """

      - pred_loc: raw offsets (tx, ty, tw, th)，相对于对应 anchor 的 cxcywh
      - anchors: [A,4] in xyxy
    """
    device = predictions[0].device
    B = predictions[0].shape[0]
    C = num_classes

    per_image = []

    for b in range(B):
        all_boxes = []
        all_scores = []
        all_labels = []
        all_scales = []

        for scale_idx, (pred_map, anchors_s_xyxy) in enumerate(zip(predictions, anchors)):
            _, CH, H, W = pred_map.shape
            num_anchors_per_loc = CH // (5 + C)

            pm = pred_map[b].permute(1, 2, 0).contiguous()
            pm = pm.view(H * W * num_anchors_per_loc, 5 + C)

            pred_loc = pm[:, :4]       # bbox offsets (tx,ty,tw,th)
            pred_obj = pm[:, 4]        # objectness logits
            pred_cls = pm[:, 5:]       # class logits

            anchors_s_xyxy = anchors_s_xyxy.to(device)
            anchors_s_cxcywh = xyxy_to_cxcywh_torch(anchors_s_xyxy)  # [A,4]

            obj_prob = torch.sigmoid(pred_obj)          # [A]
            cls_prob = torch.softmax(pred_cls, dim=-1)  # [A,C]
            cls_scores, cls_labels = cls_prob.max(dim=-1)

            scores = obj_prob * cls_scores             # [A]

            keep = scores > conf_threshold
            if keep.sum() == 0:
                continue

            scores = scores[keep]
            cls_labels = cls_labels[keep]
            pred_loc_keep = pred_loc[keep]
            anchors_keep = anchors_s_cxcywh[keep]

            # 解码 offsets -> cxcywh
            tx, ty, tw, th = pred_loc_keep.unbind(-1)
            ac_cx, ac_cy, ac_w, ac_h = anchors_keep.unbind(-1)

            cx = ac_cx + tx * ac_w
            cy = ac_cy + ty * ac_h
            w = ac_w * torch.exp(tw)
            h = ac_h * torch.exp(th)

            boxes_cxcywh = torch.stack([cx, cy, w, h], dim=-1)
            boxes = cxcywh_to_xyxy_torch(boxes_cxcywh)        # -> xyxy

            if boxes.numel() == 0:
                continue

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(cls_labels)
            all_scales.append(torch.full((boxes.size(0),), scale_idx, dtype=torch.int64, device=device))

        # 这一张图没有任何预测
        if len(all_boxes) == 0:
            per_image.append(
                {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                    "scales": np.zeros((0,), dtype=np.int64),
                }
            )
            continue

        boxes_all = torch.cat(all_boxes, dim=0)
        scores_all = torch.cat(all_scores, dim=0)
        labels_all = torch.cat(all_labels, dim=0)
        scales_all = torch.cat(all_scales, dim=0)

        if boxes_all.size(0) > max_per_image * 5:
            topk = max_per_image * 5
            scores_all, idx_topk = scores_all.topk(topk)
            boxes_all = boxes_all[idx_topk]
            labels_all = labels_all[idx_topk]
            scales_all = scales_all[idx_topk]

        if use_nms and scores_all.numel() > 0:
            try:
                import torchvision
                keep_idx = torchvision.ops.nms(boxes_all, scores_all, nms_iou_threshold)
            except Exception:
                keep_idx = []
                order = scores_all.sort(descending=True)[1].tolist()
                while order:
                    i = order.pop(0)
                    keep_idx.append(i)
                    if not order:
                        break
                    rest = torch.as_tensor(order, device=device, dtype=torch.long)
                    iou = box_iou(boxes_all[i:i+1], boxes_all[rest])[0]
                    order = [o for o, ov in zip(order, iou.tolist())
                             if ov <= nms_iou_threshold]
                keep_idx = torch.as_tensor(keep_idx, device=device, dtype=torch.long)

            boxes_all = boxes_all[keep_idx]
            scores_all = scores_all[keep_idx]
            labels_all = labels_all[keep_idx]
            scales_all = scales_all[keep_idx]

        if boxes_all.size(0) > max_per_image:
            scores_all, idx_topk = scores_all.topk(max_per_image)
            boxes_all = boxes_all[idx_topk]
            labels_all = labels_all[idx_topk]
            scales_all = scales_all[idx_topk]

        per_image.append(
            {
                "boxes": boxes_all.cpu().numpy(),
                "scores": scores_all.cpu().numpy(),
                "labels": labels_all.cpu().numpy(),
                "scales": scales_all.cpu().numpy(),
            }
        )

    return per_image



def compute_ap(predictions, ground_truths, iou_threshold=0.5):
    """
    Compute Average Precision for a single class (class-agnostic).
    """
    assert len(predictions) == len(ground_truths)

    all_boxes = []
    all_scores = []
    all_img_idx = []

    total_gts = 0
    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        pb = np.asarray(pred["boxes"], dtype=np.float32)
        ps = np.asarray(pred["scores"], dtype=np.float32)
        gb = np.asarray(gt["boxes"], dtype=np.float32)

        if gb.size > 0:
            total_gts += gb.shape[0]

        if pb.size == 0:
            continue

        all_boxes.append(pb)
        all_scores.append(ps)
        all_img_idx.append(np.full(ps.shape, img_idx, dtype=np.int32))

    if total_gts == 0:
        return 0.0
    if len(all_boxes) == 0:
        return 0.0

    all_boxes = np.concatenate(all_boxes, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_img_idx = np.concatenate(all_img_idx, axis=0)


    order = np.argsort(-all_scores)
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]
    all_img_idx = all_img_idx[order]

    gt_matched = {}
    for i, gt in enumerate(ground_truths):
        gb = np.asarray(gt["boxes"], dtype=np.float32)
        if gb.size == 0:
            gt_matched[i] = np.zeros((0,), dtype=bool)
        else:
            gt_matched[i] = np.zeros((gb.shape[0],), dtype=bool)

    tp = np.zeros((len(all_boxes),), dtype=np.float32)
    fp = np.zeros((len(all_boxes),), dtype=np.float32)

    for k in range(len(all_boxes)):
        box = torch.from_numpy(all_boxes[k]).unsqueeze(0)  # [1,4]
        img_i = int(all_img_idx[k])

        gt_boxes = np.asarray(ground_truths[img_i]["boxes"], dtype=np.float32)
        if gt_boxes.size == 0:
            fp[k] = 1.0
            continue

        gt_boxes_t = torch.from_numpy(gt_boxes)
        ious = box_iou(box, gt_boxes_t)[0].numpy()
        max_iou = ious.max()
        max_idx = ious.argmax()

        if max_iou >= iou_threshold and not gt_matched[img_i][max_idx]:
            tp[k] = 1.0
            gt_matched[img_i][max_idx] = True
        else:
            fp[k] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / (total_gts + 1e-6)
    precision = tp_cum / (tp_cum + fp_cum + 1e-6)

    # continuous AP
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

    return float(ap)



def visualize_detections(image_path, predictions, ground_truths, save_path):
    """

    Args:
        image_path:
        predictions: dict, {"boxes": [N,4], "scores": [N]}  (xyxy)
        ground_truths: dict, {"boxes": [M,4]}               (xyxy)
    """
    img = Image.open(image_path).convert("RGB")

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(img)
    ax.axis("off")

    for box, score in zip(predictions["boxes"], predictions["scores"]):
        x1, y1, x2, y2 = box
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                         linewidth=2, edgecolor="r", facecolor="none")
        ax.add_patch(rect)
        ax.text(
            x1,
            y1,
            f"{score:.2f}",
            fontsize=8,
            color="yellow",
            bbox=dict(facecolor="red", alpha=0.5),
        )

    for box in ground_truths["boxes"]:
        x1, y1, x2, y2 = box
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                         linewidth=2, edgecolor="g", facecolor="none")
        ax.add_patch(rect)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def analyze_scale_performance(
    model,
    dataloader,
    anchors,
    image_root,
    results_dir="results/visualizations",
    num_classes=3,
    image_size=224,
):
    device = next(model.parameters()).device
    model.eval()
    os.makedirs(results_dir, exist_ok=True)

    scale_areas = {0: [], 1: [], 2: []}
    scale_counts = {0: 0, 1: 0, 2: 0}

    vis_count = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            preds_raw = model(images)
            decoded = decode_predictions(
                preds_raw,
                anchors,
                num_classes=num_classes,
                image_size=image_size,
                conf_threshold=0.8,
                nms_iou_threshold=0.2,
            )

            for i in range(len(images)):
                pred_i = decoded[i]

                gt_boxes_cxcywh = targets[i]["boxes"]
                if gt_boxes_cxcywh.numel() == 0:
                    continue
                gt_boxes_xyxy = cxcywh_to_xyxy_torch(gt_boxes_cxcywh).to(device)

                boxes_pred = torch.as_tensor(pred_i["boxes"], dtype=torch.float32, device=device)
                if boxes_pred.size(0) == 0:
                    continue

                ious = box_iou(boxes_pred, gt_boxes_xyxy)  # [P, G]
                max_iou, gt_idx = ious.max(dim=1)

                scales = pred_i["scales"]  # numpy [P]
                for p_idx in range(boxes_pred.size(0)):
                    if max_iou[p_idx] >= 0.5:
                        s = int(scales[p_idx])
                        box = gt_boxes_xyxy[gt_idx[p_idx]]
                        area = float((box[2] - box[0]) * (box[3] - box[1]))
                        scale_areas[s].append(area)
                        scale_counts[s] += 1

                if vis_count < 10:
                    img_id = int(targets[i]["image_id"].item())
                    img_info = dataloader.dataset.img_dic[img_id]
                    file_name = img_info["file_name"]
                    img_path = os.path.join(image_root, file_name)

                    if os.path.exists(img_path):
                        gt_np = gt_boxes_xyxy.cpu().numpy()
                        vis_pred = {
                            "boxes": pred_i["boxes"],
                            "scores": pred_i["scores"],
                        }
                        vis_gt = {"boxes": gt_np}
                        save_path = os.path.join(results_dir, f"det_val_{vis_count:03d}.png")
                        visualize_detections(img_path, vis_pred, vis_gt, save_path)
                        vis_count += 1

    size_dict = {k: [np.sqrt(a) for a in v] for k, v in scale_areas.items()}

    # Histogram
    plt.figure(figsize=(8, 4))
    bins = np.linspace(0, image_size, 20)
    for s in size_dict:
        if len(size_dict[s]) > 0:
            plt.hist(size_dict[s], bins=bins, alpha=0.5, label=f"Scale {s}")
    plt.xlabel("Object size (sqrt area, pixels)")
    plt.ylabel("Count")
    plt.title("Object size distribution per detection scale")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "scale_size_histogram.png"), dpi=150)
    plt.close()

    # Boxplot
    plt.figure(figsize=(6, 4))
    data = [size_dict[s] if len(size_dict[s]) > 0 else [0] for s in [0, 1, 2]]
    plt.boxplot(data, labels=["scale0", "scale1", "scale2"])
    plt.ylabel("Object size (sqrt area, pixels)")
    plt.title("Scale specialization (object size)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "scale_size_boxplot.png"), dpi=150)
    plt.close()

    stats = {
        "scale_counts": scale_counts,
        "scale_mean_size": {
            int(s): (float(np.mean(v)) if len(v) > 0 else 0.0) for s, v in size_dict.items()
        },
    }
    with open(os.path.join(results_dir, "scale_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Scale performance analysis saved to", results_dir)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 3
    image_size = 224

    val_dataset = ShapeDetectionDataset(
        "./datasets/detection/val/",
        "./datasets/detection/val_annotations.json",
        transform=transform,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
    )

    model = MultiScaleDetector(num_classes=num_classes, num_anchors=3).to(device)
    anchors = build_anchors_for_model(model, image_size=image_size)

    ckpt_path = "results/best_model.pth"
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded best model from {ckpt_path}, epoch {ckpt.get('epoch', 'N/A')}")

    all_preds = []
    all_gts = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            preds_raw = model(images)
            decoded = decode_predictions(
                preds_raw,
                anchors,
                num_classes=num_classes,
                image_size=image_size,
                conf_threshold=0.8,
                nms_iou_threshold=0.2,
            )

            for i in range(len(images)):
                gt_boxes_cxcywh = targets[i]["boxes"]
                if gt_boxes_cxcywh.numel() == 0:
                    gt_boxes_xyxy = torch.zeros((0, 4), dtype=torch.float32)
                else:
                    gt_boxes_xyxy = cxcywh_to_xyxy_torch(gt_boxes_cxcywh)

                all_preds.append(
                    {
                        "boxes": decoded[i]["boxes"],
                        "scores": decoded[i]["scores"],
                    }
                )
                all_gts.append({"boxes": gt_boxes_xyxy.cpu().numpy()})

    ap = compute_ap(all_preds, all_gts, iou_threshold=0.5)
    print(f"Validation AP@0.5 (class-agnostic): {ap:.4f}")

    analyze_scale_performance(
        model,
        val_loader,
        anchors,
        image_root="./datasets/detection/val/",
        results_dir="results/visualizations",
        num_classes=num_classes,
        image_size=image_size,
    )


if __name__ == "__main__":
    main()

