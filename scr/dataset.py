# -*- coding: utf-8 -*-
"""数据加载与 train / val / test 划分。

要点：
1. 本地已有解压好的 CIFAR-10，因此 download=False，避免联网。
2. 训练集内部按 80% / 20% 划分 train / val（固定种子，保证可复现）。
3. 训练集可选数据增强；val / test 只做确定性的缩放 + 归一化，保证评估口径稳定。
4. 支持两种输入尺寸：
     img_size=32  → 从头训练的小模型（SimpleCNN / ResNet18_CIFAR），用 CIFAR 统计量归一化
     img_size=224 → ImageNet 预训练模型微调，用 ImageNet 统计量归一化
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# CIFAR-10 官方统计的通道均值 / 标准差（按 RGB 顺序）
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
# ImageNet 预训练模型要求的归一化统计量
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SubsetWithTransform(Dataset):
    """在指定索引子集上套用独立 transform。

    为什么不用官方 Subset：官方 Subset 共用底层 dataset 的 transform，
    train / val 无法使用不同预处理；这里显式持有一份 transform 更灵活。
    """

    def __init__(self, dataset: Dataset, indices, transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.dataset[self.indices[i]]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(use_aug: bool = True, img_size: int = 32):
    """返回 (train_transform, eval_transform)。

    img_size=32：小图增强用 RandomCrop(padding=4) 做平移抖动；
    img_size=224：大图增强用 RandomResizedCrop，与 ImageNet 预训练的训练分布对齐。
    eval_transform 始终只做确定性操作（Resize/CenterCrop 不需要，因为训练增强已保证尺寸），
    对 32 图保持原尺寸，对 224 图先 Resize(224)。
    """
    if img_size == 224:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        if use_aug:
            train_transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        eval_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:  # img_size == 32
        mean, std = CIFAR10_MEAN, CIFAR10_STD
        if use_aug:
            train_transform = transforms.Compose([
                # 先四周各补 4 像素（32→40），再随机裁回 32×32：等效平移抖动
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            train_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return train_transform, eval_transform


def get_dataloaders(data_root: str = './data',
                    batch_size: int = 128,
                    val_ratio: float = 0.2,
                    num_workers: int = 8,
                    seed: int = 42,
                    use_aug: bool = True,
                    img_size: int = 32):
    """构建 train / val / test 三个 DataLoader。

    参数
        data_root   : 数据集根目录，本地需存在 cifar-10-batches-py/
        batch_size  : 批大小
        val_ratio   : 从 50000 张训练集中划出作为验证集的比例
        num_workers : 子进程数（Linux GPU 下建议 8）
        seed        : 划分用的随机种子
        use_aug     : 是否对训练集施加数据增强
        img_size    : 输入尺寸，32 或 224
    """
    train_transform, eval_transform = build_transforms(use_aug=use_aug, img_size=img_size)

    # transform=None：原始 dataset 返回 PIL 图，transform 在 Subset 层按需施加
    train_full = datasets.CIFAR10(root=data_root, train=True,
                                  download=False, transform=None)
    test_set = datasets.CIFAR10(root=data_root, train=False,
                                download=False, transform=eval_transform)

    total = len(train_full)                      # 50000
    val_size = int(total * val_ratio)            # 10000
    train_size = total - val_size                # 40000

    # 固定种子的随机置乱，保证每次运行划分完全一致
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_set = SubsetWithTransform(train_full, train_indices, train_transform)
    val_set = SubsetWithTransform(train_full, val_indices, eval_transform)

    # pin_memory=True：页锁定内存加速 GPU 的 H2D 拷贝；CPU 下是无害空操作。
    # persistent_workers=True：多进程跨 epoch 不重建 worker，减少启动开销。
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=True, persistent_workers=(num_workers > 0))
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    print(f'[DATA] total_train={total}  train={train_size}  val={val_size}  '
          f'test={len(test_set)}  aug={use_aug}  workers={num_workers}  img_size={img_size}')
    return train_loader, val_loader, test_loader


# CIFAR-10 的 10 个类别名，供可视化与报告标注
CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
