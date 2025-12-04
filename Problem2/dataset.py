import os
import json
from typing import List, Dict

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader

class KeypointDataset(Dataset):
    """
    Dataset for stick-figure keypoint detection.

    JSON format example (your case):
    """

    def __init__(self, image_dir, annotation_file, output_type='heatmap',
                 heatmap_size=64, sigma=2.0):
        """
        Initialize the keypoint dataset.

        Args:
            image_dir: Path to directory containing images (e.g. ./train)
            annotation_file: Path to JSON annotations (e.g. train_annotations.json)
            output_type: 'heatmap' or 'regression'
            heatmap_size: Size of output heatmaps (for heatmap mode)
            sigma: Gaussian sigma for heatmap generation (in heatmap pixels)
        """
        assert output_type in ['heatmap', 'regression']
        self.image_dir = image_dir
        self.output_type = output_type
        self.heatmap_size = heatmap_size
        self.sigma = sigma

        # Load annotations
        with open(annotation_file, 'r') as f:
            data = json.load(f)

        # Your format: images + keypoint_names + num_keypoints
        self.samples = data["images"]
        self.keypoint_names = data.get("keypoint_names", None)
        self.num_keypoints = data.get("num_keypoints", 5)

        self.image_size = 128  # images are 128x128 grayscale (given in the spec)

        # Basic sanity check
        if self.keypoint_names is not None:
            assert len(self.keypoint_names) == self.num_keypoints, \
                "num_keypoints and keypoint_names length mismatch."

    def __len__(self):
        return len(self.samples)

    def generate_heatmap(self, keypoints, height, width):
        """
        Generate gaussian heatmaps for keypoints.

        Args:
            keypoints: Array of shape [num_keypoints, 2] in (x, y) format
                       in HEATMAP coordinates (0~width-1, 0~height-1)
            height, width: Dimensions of the heatmap

        Returns:
            heatmaps: Tensor of shape [num_keypoints, height, width]
        """
        keypoints = np.asarray(keypoints, dtype=np.float32)
        num_keypoints = keypoints.shape[0]

        heatmaps = np.zeros((num_keypoints, height, width), dtype=np.float32)

        # Precompute coordinate grid
        xs = np.arange(width, dtype=np.float32)
        ys = np.arange(height, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)

        sigma2 = 2 * (self.sigma ** 2)

        for k in range(num_keypoints):
            x, y = keypoints[k]

            # If keypoint is invalid (you可以自己约定 [-1, -1] 之类的)
            if x < 0 or y < 0:
                continue

            # Gaussian centered at (x, y)
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / sigma2)
            heatmaps[k] = g

        return torch.from_numpy(heatmaps)  # [K, H, W]

    def __getitem__(self, idx):
        """
        Return a sample from the dataset.

        Returns:
            image: Tensor of shape [1, 128, 128] (grayscale, normalized to [0,1])
            If output_type == 'heatmap':
                targets: Tensor of shape [num_keypoints, 64, 64] (heatmaps)
            If output_type == 'regression':
                targets: Tensor of shape [num_keypoints * 2]
                         (x,y for each keypoint, normalized to [0,1])
        """
        sample = self.samples[idx]

        # Your JSON: "file_name" + "keypoints"
        img_name = sample["file_name"]
        img_path = os.path.join(self.image_dir, img_name)

        # Load and preprocess image: grayscale, resize to 128x128, normalize
        img = Image.open(img_path).convert('L')
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)

        img_np = np.array(img, dtype=np.float32) / 255.0  # [H, W], 0-1
        img_tensor = torch.from_numpy(img_np).unsqueeze(0)  # [1, H, W]

        # Load keypoints: list [[x,y], ...]
        keypoints = np.array(sample["keypoints"], dtype=np.float32)  # [5, 2]

        # Just in case you later change num_keypoints in JSON
        assert keypoints.shape == (self.num_keypoints, 2), \
            f"Expected {self.num_keypoints} keypoints, got {keypoints.shape}"

        if self.output_type == 'heatmap':
            # Scale keypoints from image space (128x128) to heatmap space (heatmap_size x heatmap_size)
            scale = self.heatmap_size / float(self.image_size)
            kp_hm = keypoints * scale  # [K, 2]

            targets = self.generate_heatmap(
                kp_hm,
                height=self.heatmap_size,
                width=self.heatmap_size
            )  # [K, H, W]

        else:  # 'regression'

            kp_norm = keypoints / float(self.image_size)  # [K, 2]
            targets = torch.from_numpy(kp_norm.astype(np.float32)).view(-1)  # [K*2]

        return img_tensor, targets



train_dataset = KeypointDataset(
    image_dir="./datasets/keypoints/train",
    annotation_file="./datasets/keypoints/train_annotations.json",
    output_type="heatmap",
    heatmap_size=64,
    sigma=2.0
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
