# -*- coding: utf-8 -*-
"""四组对比实验：一键训练 + 统一测试评估 + 生成对比图与可解释性分析。

运行：
    python experiments/run_advanced.py                  # A/B/C/D 全跑 + 出图
    python experiments/run_advanced.py --only C D       # 只跑指定组
    python experiments/run_advanced.py --epochs 2       # 冒烟

四组实验（统一配方：SGD + 余弦退火 + 早停 + AMP + seed=42 + 40k/10k 划分）：
    A  SimpleCNN (32, 无增强)            —— 参数量下限 / 基线
    B  ResNet18_CIFAR (32, 从头训, 增强) —— 架构容量：A→B
    C  ResNet18 (224, ImageNet预训练)    —— 迁移学习增益：B→C
    D  MobileNetV2 (224, ImageNet预训练) —— 精度/效率权衡：C→D

严谨性：训练阶段完全不碰测试集；四组全部训练结束后，才统一加载各自 best 权重，
各评估一次测试集，仅用于横向对比汇报，不回流做任何调参。
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# 把 experiments/ 自身也加入路径，便于脚本内 import plot_curves / analyze
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.dataset import get_dataloaders
from src.models import count_parameters
from src.train import (DEFAULT_LR, build_model, build_optimizer, evaluate_test,
                       fit, get_device, load_model_from_ckpt, set_seed)

# 四组配置：每组可独立指定模型 / 预训练 / 输入尺寸 / 批大小 / 轮数 / 增强 / 调度 / 早停
EXPERIMENTS = [
    dict(key='A', name='A_simplecnn', model='simplecnn', pretrained=False,
         img_size=32, batch_size=256, epochs=25, use_aug=False,
         scheduler='cosine', early_stop=True, lr=0.01,
         desc='A: SimpleCNN + 无增强（基线下限）'),
    dict(key='B', name='B_resnet18_cifar', model='resnet18_cifar', pretrained=False,
         img_size=32, batch_size=256, epochs=30, use_aug=True,
         scheduler='cosine', early_stop=True, lr=0.01,
         desc='B: ResNet18_CIFAR 从头训练 + 增强'),
    dict(key='C', name='C_resnet18_pretrained', model='resnet18', pretrained=True,
         img_size=224, batch_size=128, epochs=15, use_aug=True,
         scheduler='cosine', early_stop=True, lr=0.01,
         desc='C: ResNet18 ImageNet 预训练微调（224）'),
    dict(key='D', name='D_mobilenetv2_pretrained', model='mobilenet_v2', pretrained=True,
         img_size=224, batch_size=128, epochs=15, use_aug=True,
         scheduler='cosine', early_stop=True, lr=0.01,
         desc='D: MobileNetV2 ImageNet 预训练微调（224，轻量）'),
]


def probe_loader(loader) -> bool:
    """试取一个 batch，确认多进程 DataLoader 在当前系统可用；失败则回退 num_workers=0。"""
    try:
        next(iter(loader))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f'[WARN] DataLoader 多进程探测失败：{exc}')
        return False


def run_experiment(cfg: dict, args, device, use_amp: bool) -> dict:
    """跑一组实验（只训练 + 验证，不碰测试集），返回最优权重路径与指标。"""
    print('\n' + '=' * 72)
    print(f'[EXP {cfg["key"]}] {cfg["desc"]}')
    print('=' * 72)

    set_seed(args.seed)

    train_loader, val_loader, _ = get_dataloaders(
        data_root=args.data_root, batch_size=cfg['batch_size'],
        val_ratio=args.val_ratio, num_workers=args.num_workers,
        seed=args.seed, use_aug=cfg['use_aug'], img_size=cfg['img_size'])

    if not probe_loader(train_loader):
        print('[WARN] 回退 num_workers=0 重新构建 DataLoader')
        train_loader, val_loader, _ = get_dataloaders(
            data_root=args.data_root, batch_size=cfg['batch_size'],
            val_ratio=args.val_ratio, num_workers=0,
            seed=args.seed, use_aug=cfg['use_aug'], img_size=cfg['img_size'])

    model = build_model(cfg['model'], pretrained=cfg['pretrained']).to(device)
    params = count_parameters(model)
    print(f'[EXP {cfg["key"]}] device={device}  img_size={cfg["img_size"]}  '
          f'params={params:,}  optim=sgd  lr={cfg["lr"]}  '
          f'scheduler={cfg["scheduler"]}  early_stop={cfg["early_stop"]}  amp={use_amp}')

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, 'sgd', cfg['lr'], args.weight_decay)
    scheduler = (CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
                 if cfg['scheduler'] == 'cosine' else None)

    log_path = os.path.join(args.log_dir, f'log_{cfg["name"]}.csv')
    ckpt_path = os.path.join(args.save_dir, f'{cfg["name"]}_best.pth')

    t_start = time.time()
    result = fit(model, train_loader, val_loader, criterion, optimizer,
                 scheduler=scheduler, device=device, epochs=cfg['epochs'],
                 patience=args.patience if cfg['early_stop'] else 0,
                 log_path=log_path, ckpt_path=ckpt_path,
                 model_name=cfg['model'], pretrained=cfg['pretrained'],
                 img_size=cfg['img_size'], use_amp=use_amp, verbose=True)
    wall_time = time.time() - t_start

    epoch_times = result['epoch_times']
    mean_epoch = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0

    print(f'[EXP {cfg["key"]}] epochs_run={result["epochs_run"]}  '
          f'stopped_early={result["stopped_early"]}  '
          f'best_epoch={result["best_epoch"]}  '
          f'best_val_acc={result["best_val_acc"]:.4f}  '
          f'mean_epoch={mean_epoch:.1f}s  wall={wall_time:.0f}s')

    return dict(key=cfg['key'], name=cfg['name'], desc=cfg['desc'],
                model=cfg['model'], pretrained=cfg['pretrained'],
                img_size=cfg['img_size'], params=params,
                epochs_run=result['epochs_run'],
                stopped_early=result['stopped_early'],
                best_epoch=result['best_epoch'],
                best_val_acc=round(result['best_val_acc'], 6),
                mean_epoch_sec=round(mean_epoch, 2),
                wall_time_sec=round(wall_time, 1),
                ckpt_path=ckpt_path, log_path=log_path, test_acc=None)


def final_test_evaluation(results, args, device, use_amp: bool):
    """四组训练全部结束后，统一加载各自最优权重，各评估一次测试集（不参与调参）。"""
    print('\n' + '=' * 78)
    print('[FINAL] 统一测试集评估（仅用于方法对比，不参与任何调参）')
    print('=' * 78)

    set_seed(args.seed)
    criterion = nn.CrossEntropyLoss()

    for r in results:
        # 每组按自己的 img_size 重建测试集 DataLoader（32 与 224 不能共用）；
        # 评估无反向传播，批大小可以比训练更大
        eval_bs = 512 if r['img_size'] == 32 else 256
        _, _, test_loader = get_dataloaders(
            data_root=args.data_root, batch_size=eval_bs,
            val_ratio=args.val_ratio, num_workers=args.num_workers,
            seed=args.seed, use_aug=False, img_size=r['img_size'])

        model = load_model_from_ckpt(r['ckpt_path'], device)
        test = evaluate_test(model, test_loader, criterion, device, use_amp=use_amp)
        r['test_acc'] = round(test['acc'], 6)
        r['test_loss'] = round(test['loss'], 6)
        print(f'[TEST {r["key"]}] {r["name"]}: '
              f'test_loss={test["loss"]:.4f}  test_acc={test["acc"]:.4f}  '
              f'(best_epoch={r["best_epoch"]})')
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


def print_summary(results):
    """打印横向对比表，报告里可直接引用。"""
    print('\n' + '=' * 96)
    print(f'{"组":<4}{"实验":<28}{"params":>10}{"epochs":>8}'
          f'{"best_val":>10}{"test_acc":>10}{"mean_ep(s)":>11}')
    print('-' * 96)
    for r in results:
        test_acc = 'N/A' if r['test_acc'] is None else f'{r["test_acc"]:.4f}'
        print(f'{r["key"]:<4}{r["name"]:<28}{r["params"]:>10,}'
              f'{r["epochs_run"]:>8}{r["best_val_acc"]:>10.4f}{test_acc:>10}'
              f'{r["mean_epoch_sec"]:>11.1f}')
    print('=' * 96)


def write_summary(results, args):
    """把全部指标落盘成 JSON，供 plot_curves / 报告直接读取。"""
    payload = {
        'seed': args.seed,
        'val_ratio': args.val_ratio,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'groups': [{k: v for k, v in r.items() if k != 'desc'} for r in results],
    }
    path = os.path.join(args.log_dir, 'summary.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f'[INFO] 汇总指标 → {path}')


def main():
    parser = argparse.ArgumentParser(description='四组对比实验 + 出图')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--only', nargs='+', choices=['A', 'B', 'C', 'D'],
                        help='只跑指定实验，例如 --only C D')
    parser.add_argument('--epochs', type=int, default=None,
                        help='覆盖所有组的 epoch 数（冒烟用）；不传则用各组默认值')
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-dir', default='./checkpoints')
    parser.add_argument('--log-dir', default='./assets')
    parser.add_argument('--skip-plots', action='store_true',
                        help='只训练不画图（调试用）')
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    selected = EXPERIMENTS if not args.only else [
        c for c in EXPERIMENTS if c['key'] in args.only]
    # --epochs 覆盖：冒烟时统一缩短
    if args.epochs is not None:
        for c in selected:
            c['epochs'] = args.epochs

    device = get_device()
    use_amp = (device.type == 'cuda')

    print(f'[RUN] 共 {len(selected)} 组：{[c["key"] for c in selected]}  '
          f'device={device}  amp={use_amp}  seed={args.seed}')

    results = [run_experiment(cfg, args, device, use_amp) for cfg in selected]

    # 训练全部结束 → 才统一评估测试集
    final_test_evaluation(results, args, device, use_amp)
    print_summary(results)
    write_summary(results, args)

    # 训练完成后自动出图：对比曲线 + 混淆矩阵/t-SNE/Grad-CAM
    if not args.skip_plots:
        try:
            import plot_curves
            plot_curves.main(results, args.log_dir)
        except Exception as exc:  # noqa: BLE001
            print(f'[WARN] plot_curves 失败：{exc}')
        try:
            import analyze
            analyze.main(results, args.log_dir, args.data_root, device, use_amp)
        except Exception as exc:  # noqa: BLE001
            print(f'[WARN] analyze 失败：{exc}')

    print('\n[ALL DONE] 四组实验 + 出图流程结束。')


if __name__ == '__main__':
    main()
