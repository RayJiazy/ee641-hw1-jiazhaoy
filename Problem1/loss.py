# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import match_anchors_to_targets, xyxy_to_cxcywh


class DetectionLoss(nn.Module):
    def __init__(self, num_classes=3, image_size=224):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size  # 输入已被 resize 到 image_size x image_size

    def forward(self, predictions, targets, anchors):
        """
        predictions: list of feature maps from different scales.
        """
        device = predictions[0].device
        B = predictions[0].shape[0]
        C = self.num_classes

        loss_obj_total = 0.0
        loss_cls_total = 0.0
        loss_loc_total = 0.0
        num_pos_total = 0

        for scale_idx, (pred_map, anchors_s_xyxy) in enumerate(zip(predictions, anchors)):
            B, CH, H, W = pred_map.shape
            num_anchors_per_loc = CH // (5 + C)

            # [B, H, W, A*(5+C)] -> [B, H*W*A, 5+C]
            pred_map = pred_map.permute(0, 2, 3, 1).contiguous()
            pred_map = pred_map.view(B, H * W * num_anchors_per_loc, 5 + C)

            pred_loc = pred_map[..., :4]   # raw bbox offsets (tx,ty,tw,th)
            pred_obj = pred_map[..., 4]    # [B, A_total]
            pred_cls = pred_map[..., 5:]   # [B, A_total, C]

            anchors_s_xyxy = anchors_s_xyxy.to(device)            # [A_total, 4] xyxy
            anchors_s_cxcywh = xyxy_to_cxcywh(anchors_s_xyxy)     # [A_total, 4] cxcywh

            for b in range(B):
                target = targets[b]
                boxes_gt = target["boxes"].to(device)   # (cx, cy, w, h) pixels
                labels_gt = target["labels"].to(device)

                matched_labels, matched_boxes, pos_mask, neg_mask = \
                    match_anchors_to_targets(anchors_s_xyxy, boxes_gt, labels_gt)

                # objectness targets
                obj_target = torch.zeros_like(pred_obj[b])
                obj_target[pos_mask] = 1.0

                obj_loss_all = F.binary_cross_entropy_with_logits(
                    pred_obj[b], obj_target, reduction="none"
                )

                # hard negative mining
                selected_neg_mask = self.hard_negative_mining(
                    obj_loss_all.detach(), pos_mask, neg_mask, ratio=3
                )

                pos_indices = pos_mask.nonzero(as_tuple=False).view(-1)
                num_pos = pos_indices.numel()

                if num_pos > 0:
                    num_pos_total += num_pos

                    # ----------------------
                    # 位置回归：anchor-relative offsets
                    # ----------------------
                    gt_boxes = matched_boxes[pos_indices].to(device)        # [P,4] cxcywh
                    anchor_boxes = anchors_s_cxcywh[pos_indices]           # [P,4] cxcywh

                    eps = 1e-6
                    gt_cx, gt_cy, gt_w, gt_h = gt_boxes.unbind(-1)
                    ac_cx, ac_cy, ac_w, ac_h = anchor_boxes.unbind(-1)

                    t_cx = (gt_cx - ac_cx) / (ac_w + eps)
                    t_cy = (gt_cy - ac_cy) / (ac_h + eps)
                    t_w = torch.log(gt_w / (ac_w + eps))
                    t_h = torch.log(gt_h / (ac_h + eps))

                    target_offsets = torch.stack([t_cx, t_cy, t_w, t_h], dim=-1)  # [P,4]
                    pred_offsets = pred_loc[b, pos_indices]                        # [P,4]

                    loss_loc = F.smooth_l1_loss(
                        pred_offsets, target_offsets, reduction="sum"
                    )

                    # ----------------------
                    # 分类 loss: CE over C classes; matched_labels=1..C, 0=bg
                    # ----------------------
                    gt_classes = matched_labels[pos_indices] - 1   # → 0..C-1
                    cls_logits = pred_cls[b, pos_indices]          # [P,C]
                    loss_cls = F.cross_entropy(
                        cls_logits, gt_classes, reduction="sum"
                    )
                else:
                    loss_loc = torch.tensor(0.0, device=device)
                    loss_cls = torch.tensor(0.0, device=device)

                # objectness loss (pos + mined neg)
                obj_mask = pos_mask | selected_neg_mask
                if obj_mask.any():
                    loss_obj = (obj_loss_all[obj_mask]).sum()
                else:
                    loss_obj = torch.tensor(0.0, device=device)

                loss_obj_total += loss_obj
                loss_cls_total += loss_cls
                loss_loc_total += loss_loc

        if num_pos_total > 0:
            loss_obj_total = loss_obj_total / num_pos_total
            loss_cls_total = loss_cls_total / num_pos_total
            loss_loc_total = loss_loc_total / num_pos_total

        loss_total = loss_obj_total + loss_cls_total + 2.0 * loss_loc_total

        return {
            "loss_obj": loss_obj_total,
            "loss_cls": loss_cls_total,
            "loss_loc": loss_loc_total,
            "loss_total": loss_total,
        }

    def hard_negative_mining(self, loss, pos_mask, neg_mask, ratio=3):
        device = loss.device
        num_pos = pos_mask.sum().item()
        selected_neg_mask = torch.zeros_like(neg_mask, dtype=torch.bool, device=device)

        neg_indices = neg_mask.nonzero(as_tuple=False).view(-1)
        if num_pos == 0 or neg_indices.numel() == 0:
            return selected_neg_mask

        num_neg = min(int(ratio * num_pos), neg_indices.numel())
        if num_neg == 0:
            return selected_neg_mask

        neg_loss = loss[neg_indices]
        _, idx = torch.topk(neg_loss, num_neg)
        chosen = neg_indices[idx]
        selected_neg_mask[chosen] = True
        return selected_neg_mask
