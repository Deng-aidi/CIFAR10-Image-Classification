# -*- coding: utf-8 -*-
"""模型工厂：基线小模型 + 从头训练 ResNet18 + ImageNet 预训练微调模型。

各模型输入尺寸约定（与 dataset.build_transforms 对齐）：
    simplecnn       : 32×32，从头训练
    resnet18_cifar  : 32×32，从头训练（把 ResNet18 改造成适配小图）
    resnet18        : 224×224，ImageNet 预训练微调
    mobilenet_v2    : 224×224，ImageNet 预训练微调（轻量，3.5M 参数）

为什么预训练要 224 输入：
    预训练权重是在 224×224 ImageNet 上训出来的，直接喂 32 会与权重感受野严重失配；
    保持 224 是最稳、精度最高的做法。
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (MobileNet_V2_Weights, ResNet18_Weights,
                                resnet18, mobilenet_v2)


class SimpleCNN(nn.Module):
    """三卷积块的轻量 CNN，参数量约 11.4 万。

    维度流水（B 为 batch size）：
        输入         [B, 3, 32, 32]
        Block1       [B, 32, 16, 16]   Conv3×3 + BN + ReLU + MaxPool2
        Block2       [B, 64, 8, 8]
        Block3       [B, 128, 4, 4]
        Flatten      [B, 2048]
        Linear       [B, 10]
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()

        def block(in_ch: int, out_ch: int) -> nn.Sequential:
            # bias=False：紧跟 BatchNorm，偏置会被 BN 的 beta 抵消，属冗余参数
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)          # [B, 128, 4, 4]
        return self.classifier(x)     # [B, 10]


class ResNet18_CIFAR(nn.Module):
    """把 torchvision ResNet18 改造成适配 32×32 输入的小图版本（从头训练）。

    两处 CIFAR 适配：
      1) 首层 7×7 stride2 卷积 → 3×3 stride1 padding1（保持 32×32，不丢细粒度信息）
      2) 去掉首层后的 MaxPool（再砍半会变 8×8，对小图过于激进）
    维度流水：输入 [B,3,32,32] → ... → layer4 后 [B,512,4,4] → 全局平均池化 → fc 512→10
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        net = resnet18(weights=None)           # 随机初始化，不加载预训练
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(name: str, pretrained: bool = False, num_classes: int = 10) -> nn.Module:
    """按名称构建模型。

    pretrained 仅对 resnet18 / mobilenet_v2 生效（加载 ImageNet 权重，仅替换分类头）。
    """
    if name == 'simplecnn':
        return SimpleCNN(num_classes=num_classes)

    if name == 'resnet18_cifar':
        # 强制从头训练：32×32 适配版没有对应预训练权重
        return ResNet18_CIFAR(num_classes=num_classes)

    if name == 'resnet18':
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net

    if name == 'mobilenet_v2':
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        net = mobilenet_v2(weights=weights)
        # MobileNetV2 的分类头是 Sequential(Dropout, Linear)，替换整个头
        in_features = net.classifier[1].in_features
        net.classifier = nn.Linear(in_features, num_classes)
        return net

    raise ValueError(f'unknown model: {name}')


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数总量（只累加 requires_grad=True，冻结层不计）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
