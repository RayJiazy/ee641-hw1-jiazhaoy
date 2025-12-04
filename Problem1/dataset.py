# dataset.py
import os
import json
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from torchvision import transforms


class ShapeDetectionDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transform=None):
        """
        Initialize the dataset.

        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to JSON annotations
                            bbox format = [x1, y1, x2, y2]
            transform: Optional transform to apply to images.
                      If it accepts (image, target), we pass both.
        """
        self.image_dir = image_dir
        self.transform = transform

        with open(annotation_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco.get("images", [])
        self.anns = coco.get("annotations", [])

        # img_id -> image info
        self.img_dic = {im["id"]: im for im in self.images}

        # img_id -> list of anns
        self.img_to_anns = {}
        for ann in self.anns:
            img_id = ann["image_id"]
            self.img_to_anns.setdefault(img_id, []).append(ann)

        # category id -> label (0..num_classes-1)
        cate = coco.get("categories", [])
        if cate:
            cat_ids_in_order = [c["id"] for c in cate]
        else:
            cat_ids_in_order = sorted({a["category_id"] for a in self.anns})
        self.catid_to_label = {cid: i for i, cid in enumerate(cat_ids_in_order)}

    def __len__(self):
        """Return the total number of samples."""
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        img_path = os.path.join(self.image_dir, file_name)

        image = Image.open(img_path).convert("RGB")
        anns = self.img_to_anns.get(img_id, [])

        boxes = []
        labels = []

        for ann in anns:
            if "bbox" in ann:
                # NOW: bbox is [x1, y1, x2, y2]
                x1, y1, x2, y2 = ann["bbox"]

                # 转成中心格式 (cx, cy, w, h) —— 和模型 / loss 一致
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                bw = x2 - x1
                bh = y2 - y1

                boxes.append([cx, cy, bw, bh])
                labels.append(self.catid_to_label[ann["category_id"]])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,          # [N,4], format = (cx, cy, w, h) in pixels
            "labels": labels,        # [N]
            "image_id": torch.tensor([img_id]),
        }

        # 图像变换
        if self.transform is not None:
            # 支持两种写法：
            # 1) 自定义 transform(image, target)
            # 2) 普通 torchvision.transforms(image)
            try:
                image, target = self.transform(image, target)
            except TypeError:
                image = self.transform(image)
        else:
            image = F.to_tensor(image)

        return image, target


# 如果你需要一个简单的图像归一化 transform（不动 boxes）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.6957, 0.7836, 0.8725],
                         std=[0.4301, 0.3638, 0.3021])
])

# 示例：如果不需要 transform，直接：
# ds = ShapeDetectionDataset("./datasets/detection/train/",
#                            "./datasets/detection/train_annotations.json")
