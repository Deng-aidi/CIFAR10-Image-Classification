# -*- coding: utf-8 -*-
"""训练脚本：数据增强 + 优化器/调度器可切换 + 早停 + AMP + 测试集评估。

运行：
    python src/train.py --model simplecnn --epochs 25
    python src/train.py --model resnet18 --pretrained --img-size 224 --epochs 15

可复用接口（供 experiments/ 调用）：
    set_seed / build_model / build_optimizer / train_one_epoch / evaluate /
    evaluate_test / fit / load_model_from_ckpt

默认训练策略（CIFAR 上的稳定标配）：
    SGD + momentum=0.9 + weight_decay=5e-4，初始 lr=0.01
    CosineAnnealingLR（T_max = 总 epoch 数）
    早停：验证集 loss 连续 patience(=7) 个 epoch 未刷新最小值则终止
    AMP：仅在 CUDA 可用时自动启用，CPU 下自动跳过
"""

import argparse
import csv
import os
import random
import time

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

try:  # 兼容 `python src/train.py` 与 `python -m src.train` 两种运行方式
    from .dataset import CIFAR10_CLASSES, get_dataloaders
    from .models import build_model, count_parameters
except ImportError:
    from dataset import CIFAR10_CLASSES, get_dataloaders
    from models import build_model, count_parameters

# 各优化器的推荐初始学习率：SGD 需要大步长，Adam 对步长更敏感
DEFAULT_LR = {'sgd': 0.01, 'adam': 1e-3}


def set_seed(seed: int) -> None:
    """固定所有随机源，保证同一配置下结果可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """探测设备并打印关键信息，便于确认训练确实跑在 GPU 上。"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'[INFO] CUDA available: True  '
              f'GPU={torch.cuda.get_device_name(0)}  '
              f'torch={torch.__version__}  cuda={torch.version.cuda}  '
              f'cudnn={torch.backends.cudnn.enabled}')
        # 输入尺寸固定时开启 benchmark，自动挑选最快的卷积算法
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device('cpu')
        print(f'[INFO] CUDA available: False，使用 CPU 训练 '
              f'(torch={torch.__version__}, cuda={torch.version.cuda})')
    return device


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float):
    """构建优化器。

    SGD + momentum=0.9 是 CIFAR 分类的经典组合：配合 lr=0.01 与余弦退火，
    比 Adam 更不容易在前期震荡。Adam 则把步长压到 1e-3 量级才稳定。
    """
    if name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                               weight_decay=weight_decay)
    if name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr,
                                weight_decay=weight_decay)
    raise ValueError(f'unknown optimizer: {name}')


def train_one_epoch(model, loader, criterion, optimizer, device,
                    use_amp: bool = False, scaler=None) -> float:
    """训练一个 epoch，返回按样本数加权的平均损失。"""
    model.train()
    total_loss, total_samples = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # autocast 仅在 CUDA + 启用时生效；CPU 下是普通 fp32 前向
        with autocast('cuda', enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp: bool = False):
    """在给定数据集上评估，返回 (平均损失, 准确率)。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast('cuda', enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_test(model, test_loader, criterion, device, use_amp: bool = False) -> dict:
    """测试集评估的唯一入口（单独封装，保证「测试集只用一次」在代码层面可审查）。"""
    test_loss, test_acc = evaluate(model, test_loader, criterion, device, use_amp=use_amp)
    return dict(loss=test_loss, acc=test_acc)


def fit(model, train_loader, val_loader, criterion, optimizer,
        scheduler=None, device='cpu', epochs: int = 25, patience: int = 7,
        log_path: str = 'assets/log.csv', ckpt_path: str = 'checkpoints/best.pth',
        model_name: str = '', pretrained: bool = False, img_size: int = 32,
        use_amp: bool = False, verbose: bool = True):
    """训练流程：训练 + 验证 + 可选余弦退火 + 可选早停 + AMP + 日志 + 最优权重。

    参数
        scheduler : 传 None 表示不启用学习率调度（恒为初始 lr）
        patience  : <=0 表示禁用早停
        use_amp   : 是否启用混合精度（仅 CUDA 下生效）

    返回 dict：history / best_val_acc / best_epoch / epochs_run /
                stopped_early / epoch_times（每轮秒数，供报告记录耗时）
    """
    os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(ckpt_path) or '.', exist_ok=True)

    scaler = GradScaler('cuda', enabled=use_amp) if use_amp else None

    history = []
    epoch_times = []
    best_val_acc, best_epoch = 0.0, 0
    best_val_loss = float('inf')
    bad_epochs = 0
    stopped_early = False
    epochs_run = 0

    csv_file = open(log_path, 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(csv_file, fieldnames=[
        'epoch', 'train_loss', 'val_loss', 'val_acc', 'learning_rate', 'epoch_time_sec'])
    writer.writeheader()

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                     use_amp=use_amp, scaler=scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp=use_amp)
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0
        epoch_times.append(elapsed)

        epochs_run = epoch
        record = dict(epoch=epoch,
                      train_loss=round(train_loss, 6),
                      val_loss=round(val_loss, 6),
                      val_acc=round(val_acc, 6),
                      learning_rate=round(current_lr, 8),
                      epoch_time_sec=round(elapsed, 2))
        history.append(record)
        writer.writerow(record)
        csv_file.flush()

        # 最优权重按验证集准确率保存，与报告里的「最优模型」口径一致；
        # 同时存入模型配置（name/pretrained/img_size），让评估脚本能无损重建模型
        improved_acc = val_acc > best_val_acc
        if improved_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_name': model_name,
                'pretrained': pretrained,
                'img_size': img_size,
                'num_classes': 10,
                'epoch': epoch,
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, ckpt_path)

        # 早停看验证 loss：它往往比 acc 更早饱和，信号更灵敏
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose:
            flag = '  <- best' if improved_acc else ''
            print(f'[Epoch {epoch:>3}/{epochs}] '
                  f'train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  '
                  f'val_acc={val_acc:.4f}  lr={current_lr:.6f}  '
                  f'time={elapsed:.1f}s{flag}')

        if patience > 0 and bad_epochs >= patience:
            stopped_early = True
            if verbose:
                print(f'[EARLY STOP] val_loss 连续 {patience} 个 epoch 未下降，'
                      f'于 epoch {epoch} 提前结束')
            break

    csv_file.close()

    return dict(history=history, best_val_acc=best_val_acc, best_epoch=best_epoch,
                epochs_run=epochs_run, stopped_early=stopped_early,
                epoch_times=epoch_times)


def load_model_from_ckpt(ckpt_path: str, device) -> nn.Module:
    """从 checkpoint 无损重建模型（依赖 ckpt 里存的 model_name/pretrained/img_size）。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt['model_name'], pretrained=ckpt.get('pretrained', False),
                        num_classes=ckpt.get('num_classes', 10)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model


def main():
    parser = argparse.ArgumentParser(description='CIFAR-10 训练')
    parser.add_argument('--model', choices=['simplecnn', 'resnet18_cifar',
                                            'resnet18', 'mobilenet_v2'],
                        default='simplecnn')
    parser.add_argument('--pretrained', action='store_true',
                        help='对 resnet18 / mobilenet_v2 加载 ImageNet 预训练权重')
    parser.add_argument('--img-size', type=int, default=32, choices=[32, 224])
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=None,
                        help='不传则用推荐值：SGD=0.01 / Adam=1e-3')
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--optimizer', choices=['sgd', 'adam'], default='sgd')
    parser.add_argument('--scheduler', choices=['cosine', 'none'], default='cosine')
    parser.add_argument('--patience', type=int, default=7, help='<=0 表示禁用早停')
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-aug', dest='use_aug', action='store_true',
                        default=True)
    parser.add_argument('--no-aug', dest='use_aug', action='store_false')
    parser.add_argument('--save-dir', default='./checkpoints')
    parser.add_argument('--log-dir', default='./assets')
    args = parser.parse_args()

    lr = args.lr if args.lr is not None else DEFAULT_LR[args.optimizer]

    set_seed(args.seed)
    device = get_device()
    use_amp = (device.type == 'cuda')

    train_loader, val_loader, test_loader = get_dataloaders(
        data_root=args.data_root, batch_size=args.batch_size,
        val_ratio=args.val_ratio, num_workers=args.num_workers,
        seed=args.seed, use_aug=args.use_aug, img_size=args.img_size)

    model = build_model(args.model, pretrained=args.pretrained).to(device)
    print(f'[INFO] model={args.model}  pretrained={args.pretrained}  '
          f'img_size={args.img_size}  params={count_parameters(model):,}  '
          f'optim={args.optimizer}  lr={lr}  amp={use_amp}')

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, args.optimizer, lr, args.weight_decay)
    scheduler = (CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.scheduler == 'cosine' else None)

    tag = f'{args.model}_{"pretrained" if args.pretrained else "scratch"}'
    ckpt_path = os.path.join(args.save_dir, f'{tag}_best.pth')
    result = fit(model, train_loader, val_loader, criterion, optimizer,
                 scheduler=scheduler, device=device, epochs=args.epochs,
                 patience=args.patience,
                 log_path=os.path.join(args.log_dir, f'log_{tag}.csv'),
                 ckpt_path=ckpt_path, model_name=args.model,
                 pretrained=args.pretrained, img_size=args.img_size,
                 use_amp=use_amp)

    # 训练结束、配置锁定后才碰测试集，且只评一次
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    test = evaluate_test(model, test_loader, criterion, device, use_amp=use_amp)

    print(f'\n[DONE] epochs_run={result["epochs_run"]}  '
          f'stopped_early={result["stopped_early"]}  '
          f'best_epoch={result["best_epoch"]}  '
          f'best_val_acc={result["best_val_acc"]:.4f}')
    print(f'[TEST] test_loss={test["loss"]:.4f}  test_acc={test["acc"]:.4f}')


if __name__ == '__main__':
    main()
