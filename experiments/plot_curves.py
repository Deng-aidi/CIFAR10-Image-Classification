# -*- coding: utf-8 -*-
"""根据各组训练日志 CSV 生成对比图。

生成：
    assets/fig_val_acc_curves.png   四组验证集准确率曲线叠加
    assets/fig_loss_curves.png      四组 train/val loss（上下两个子图）
    assets/fig_test_acc_bar.png     四组最终测试集准确率柱状图
"""

import csv
import os

import matplotlib
matplotlib.use('Agg')  # 无显示环境（Linux 服务器）下也能保存图片
import matplotlib.pyplot as plt

# 每组的展示名与配色，报告里保持一致
STYLE = {
    'A': dict(label='A: SimpleCNN (scratch)', color='#1f77b4'),
    'B': dict(label='B: ResNet18 (scratch)', color='#ff7f0e'),
    'C': dict(label='C: ResNet18 (ImageNet)', color='#2ca02c'),
    'D': dict(label='D: MobileNetV2 (ImageNet)', color='#d62728'),
}


def _read_csv(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def main(results, log_dir: str):
    # ---- 1. 验证集准确率曲线 ----
    plt.figure(figsize=(9, 5))
    for r in results:
        rows = _read_csv(r['log_path'])
        epochs = [int(x['epoch']) for x in rows]
        val_acc = [float(x['val_acc']) for x in rows]
        s = STYLE.get(r['key'], dict(label=r['key'], color='gray'))
        plt.plot(epochs, val_acc, marker='o', markersize=3, lw=1.8, **s)
    plt.axhline(0.80, color='gray', ls='--', lw=1, alpha=0.6, label='80% threshold')
    plt.xlabel('Epoch'); plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy Curves (CIFAR-10)')
    plt.legend(fontsize=9); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_val_acc_curves.png'), dpi=150)
    plt.close()

    # ---- 2. train / val loss 曲线（双子图） ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for r in results:
        rows = _read_csv(r['log_path'])
        epochs = [int(x['epoch']) for x in rows]
        tl = [float(x['train_loss']) for x in rows]
        vl = [float(x['val_loss']) for x in rows]
        s = STYLE.get(r['key'], dict(label=r['key'], color='gray'))
        axes[0].plot(epochs, tl, marker='o', markersize=3, lw=1.6, **s)
        axes[1].plot(epochs, vl, marker='o', markersize=3, lw=1.6, **s)
    axes[0].set_title('Train Loss'); axes[0].set_xlabel('Epoch')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_title('Validation Loss'); axes[1].set_xlabel('Epoch')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_loss_curves.png'), dpi=150)
    plt.close()

    # ---- 3. 测试集准确率柱状图 ----
    keys = [r['key'] for r in results]
    labels = [STYLE.get(k, dict(label=k))['label'] for k in keys]
    accs = [r['test_acc'] if r['test_acc'] is not None else 0 for r in results]
    colors = [STYLE.get(k, dict(color='gray'))['color'] for k in keys]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(range(len(keys)), accs, color=colors, width=0.6)
    for b, a in zip(bars, accs):
        plt.text(b.get_x() + b.get_width() / 2, a + 0.003, f'{a*100:.2f}%',
                 ha='center', fontsize=10)
    plt.axhline(0.80, color='gray', ls='--', lw=1, alpha=0.6, label='80% 硬线')
    plt.xticks(range(len(keys)), labels, rotation=15, fontsize=8)
    plt.ylabel('Test Accuracy'); plt.ylim(0, 1.0)
    plt.title('Test Accuracy Comparison (CIFAR-10)')
    plt.legend(); plt.grid(axis='y', alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_test_acc_bar.png'), dpi=150)
    plt.close()

    print(f'[PLOT] 已生成 fig_val_acc_curves.png / fig_loss_curves.png / fig_test_acc_bar.png')


if __name__ == '__main__':
    # 允许单独运行：读 assets/summary.json
    import json
    log_dir = './assets'
    with open(os.path.join(log_dir, 'summary.json'), encoding='utf-8') as f:
        data = json.load(f)
    main(data['groups'], log_dir)
