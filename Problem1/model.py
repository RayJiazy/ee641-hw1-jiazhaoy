import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_anchors, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.pred = nn.Conv2d(
            in_channels,
            num_anchors * (5 + num_classes),  # 4 bbox + 1 obj + num_classes
            kernel_size=1,
        )

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = self.pred(x)
        return x


class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes=3, num_anchors=3):
        """
        num_classes: 不包含背景
        num_anchors: 每个 cell 的 anchor 数
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # Backbone 4 blocks
        # Block 1: 3→32 (stride=1), 32→64 (stride=2) [224→112]
        self.conv1_1 = ConvBlock(3, 32, stride=1)
        self.conv1_2 = ConvBlock(32, 64, stride=2)

        # Block 2: 64→128 (stride=2) [112→56]  => scale1
        self.conv2 = ConvBlock(64, 128, stride=2)

        # Block 3: 128→256 (stride=2) [56→28]  => scale2
        self.conv3 = ConvBlock(128, 256, stride=2)

        # Block 4: 256→512 (stride=2) [28→14]  => scale3
        self.conv4 = ConvBlock(256, 512, stride=2)

        # Detection heads
        self.head1 = DetectionHead(128, num_anchors, num_classes)  # 56x56
        self.head2 = DetectionHead(256, num_anchors, num_classes)  # 28x28
        self.head3 = DetectionHead(512, num_anchors, num_classes)  # 14x14

    def forward(self, x):
        """
        x: [B,3,224,224]
        return: list of 3 feature maps:
          each: [B, num_anchors*(5+num_classes), H, W]
        """
        x = self.conv1_1(x)
        x = self.conv1_2(x)  # [B,64,112,112]

        s1 = self.conv2(x)   # [B,128,56,56]
        s2 = self.conv3(s1)  # [B,256,28,28]
        s3 = self.conv4(s2)  # [B,512,14,14]

        p1 = self.head1(s1)
        p2 = self.head2(s2)
        p3 = self.head3(s3)

        return [p1, p2, p3]
