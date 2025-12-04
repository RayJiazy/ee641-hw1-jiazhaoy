import torch
import numpy as np


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [N,4] with (cx, cy, w, h)
    return: [N,4] with (x1, y1, x2, y2)
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))

    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return torch.stack([x1, y1, x2, y2], dim=-1)


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [N,4] with (x1, y1, x2, y2)
    return: [N,4] with (cx, cy, w, h)
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))

    x1, y1, x2, y2 = boxes.unbind(-1)
    w = x2 - x1
    h = y2 - y1
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def generate_anchors(feature_map_sizes, anchor_scales, image_size=224):
    all_anchors = []
    for (fm_h, fm_w), scales in zip(feature_map_sizes, anchor_scales):
        stride = image_size / float(fm_h)  # 224→56/28/14

        anchors = []
        for i in range(fm_h):
            for j in range(fm_w):
                cx = (j + 0.5) * stride
                cy = (i + 0.5) * stride
                for s in scales:
                    w = s
                    h = s
                    x1 = cx - w / 2.0
                    y1 = cy - h / 2.0
                    x2 = cx + w / 2.0
                    y2 = cy + h / 2.0
                    anchors.append([x1, y1, x2, y2])
        anchors = torch.tensor(anchors, dtype=torch.float32)
        all_anchors.append(anchors)
    return all_anchors


def compute_iou(boxes1, boxes2):
    """
    boxes1: [N,4] (x1,y1,x2,y2)
    boxes2: [M,4] (x1,y1,x2,y2)
    return: [N,M]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32)

    b1 = boxes1.unsqueeze(1)  # [N,1,4]
    b2 = boxes2.unsqueeze(0)  # [1,M,4]

    x1 = torch.max(b1[..., 0], b2[..., 0])
    y1 = torch.max(b1[..., 1], b2[..., 1])
    x2 = torch.min(b1[..., 2], b2[..., 2])
    y2 = torch.min(b1[..., 3], b2[..., 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])

    union = area1.unsqueeze(1) + area2.unsqueeze(0) - inter
    iou = inter / union.clamp(min=1e-6)
    return iou


def match_anchors_to_targets(anchors,
                             target_boxes,
                             target_labels,
                             pos_threshold=0.5,
                             neg_threshold=0.3):
    """
    anchors: [A,4] (x1,y1,x2,y2)
    target_boxes: [T,4]  (cx, cy, w, h)
    target_labels: [T]
    """
    A = anchors.shape[0]
    device = anchors.device

    matched_labels = torch.zeros((A,), dtype=torch.long, device=device)
    matched_boxes = torch.zeros((A, 4), dtype=torch.float32, device=device)
    pos_mask = torch.zeros((A,), dtype=torch.bool, device=device)
    neg_mask = torch.zeros((A,), dtype=torch.bool, device=device)

    if target_boxes.numel() == 0:
        neg_mask[:] = True
        return matched_labels, matched_boxes, pos_mask, neg_mask

    # GT: (cx,cy,w,h) -> (x1,y1,x2,y2) for IoU
    gt_xyxy = cxcywh_to_xyxy(target_boxes.to(device))

    # IoU in xyxy space
    iou = compute_iou(anchors, gt_xyxy)  # [A,T]

    best_iou, best_idx = iou.max(dim=1)
    best_iou_t, best_anchor_for_gt = iou.max(dim=0)

    pos_mask = best_iou >= pos_threshold
    neg_mask = best_iou < neg_threshold

    pos_mask[best_anchor_for_gt] = True

    matched_boxes[pos_mask] = target_boxes[best_idx[pos_mask]].to(device)
    matched_labels[pos_mask] = target_labels[best_idx[pos_mask]].to(device) + 1

    neg_mask[~(pos_mask | neg_mask)] = False

    return matched_labels, matched_boxes, pos_mask, neg_mask
