import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints=5):
        """
        Initialize the heatmap regression network.

        Args:
            num_keypoints: Number of keypoints to detect
        """
        super().__init__()
        self.num_keypoints = num_keypoints

        # -------- Encoder (shared structure) --------
        # Input: [B, 1, 128, 128]

        # Conv1: Conv(1→32) → BN → ReLU → MaxPool (128→64)
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )

        # Conv2: Conv(32→64) → BN → ReLU → MaxPool (64→32)
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )

        # Conv3: Conv(64→128) → BN → ReLU → MaxPool (32→16)
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )

        # Conv4: Conv(128→256) → BN → ReLU → MaxPool (16→8)
        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )

        # -------- Decoder for heatmaps --------
        # Deconv4: ConvTranspose(256→128) → BN → ReLU (8→16)
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),  # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Deconv3: ConvTranspose(256→64) → BN → ReLU (16→32)
        # (input channels = 128 from dec4 + 128 from enc3 skip)
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),   # 16 -> 32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Deconv2: ConvTranspose(128→32) → BN → ReLU (32→64)
        # (input channels = 64 from dec3 + 64 from enc2 skip)
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),   # 32 -> 64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # Final: Conv(32→num_keypoints) (no activation)
        self.out_conv = nn.Conv2d(32, self.num_keypoints, kernel_size=1)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [batch, 1, 128, 128]

        Returns:
            heatmaps: Tensor of shape [batch, num_keypoints, 64, 64]
        """
        # Encoder
        e1 = self.enc1(x)   # [B, 32, 64, 64]
        e2 = self.enc2(e1)  # [B, 64, 32, 32]
        e3 = self.enc3(e2)  # [B, 128, 16, 16]
        e4 = self.enc4(e3)  # [B, 256, 8, 8]

        # Decoder with skip connections
        d4 = self.dec4(e4)                # [B, 128, 16, 16]
        d4 = torch.cat([d4, e3], dim=1)   # [B, 256, 16, 16]

        d3 = self.dec3(d4)                # [B, 64, 32, 32]
        d3 = torch.cat([d3, e2], dim=1)   # [B, 128, 32, 32]

        d2 = self.dec2(d3)                # [B, 32, 64, 64]

        out = self.out_conv(d2)           # [B, num_keypoints, 64, 64]
        return out


class RegressionNet(nn.Module):
    def __init__(self, num_keypoints=5):
        """
        Initialize the direct regression network.

        Args:
            num_keypoints: Number of keypoints to detect
        """
        super().__init__()
        self.num_keypoints = num_keypoints

        # -------- Encoder (same architecture as HeatmapNet) --------
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )

        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )

        # -------- Regression head --------
        # Global Average Pooling -> FC layers -> Sigmoid
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_keypoints * 2)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [batch, 1, 128, 128]

        Returns:
            coords: Tensor of shape [batch, num_keypoints * 2]
                    Values in range [0, 1] (normalized coordinates)
        """
        # Encoder
        e1 = self.enc1(x)   # [B, 32, 64, 64]
        e2 = self.enc2(e1)  # [B, 64, 32, 32]
        e3 = self.enc3(e2)  # [B, 128, 16, 16]
        e4 = self.enc4(e3)  # [B, 256, 8, 8]

        # Global Average Pooling
        pooled = F.adaptive_avg_pool2d(e4, (1, 1))  # [B, 256, 1, 1]
        pooled = pooled.view(pooled.size(0), -1)    # [B, 256]

        # FC head
        x = self.fc1(pooled)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        coords = torch.sigmoid(x)  # [B, num_keypoints*2], normalized to [0,1]

        return coords
