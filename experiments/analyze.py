# -*- coding: utf-8 -*-
"""可解释性分析：加载表现最好的模型，生成三张图。

生成（全部基于测试集，不参与训练/调参）：
    assets/fig_confusion_matrix.png   归一化混淆矩阵（按行 = 召回率）
    assets/fig_tsne.png               倒数第二层特征的 t-SNE 2D 聚类
    assets/fig_gradcam.png            Grad-CAM 类激活热力图（4 张预测正确 + 4 张预测错误）

Grad-CAM 为自实现（不引第三方库）：对目标卷积层注册前向/反向钩子，
用类别分数对特征图的梯度做全局平均池化得到通道权重，再加权求和得到热力图。
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# 同时支持「python experiments/analyze.py」直接运行与被 run_advanced 导入
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dataset import (CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD,
                         IMAGENET_MEAN, IMAGENET_STD, get_dataloaders)
from src.train import evaluate, load_model_from_ckpt


def _get_target_layer(model, model_name: str):
    """返回 Grad-CAM 要挂钩的最后一个卷积层模块。"""
    if model_name == 'simplecnn':
        return model.features
    if model_name == 'resnet18_cifar':
        return model.net.layer4
    if model_name == 'resnet18':
        return model.layer4
    if model_name == 'mobilenet_v2':
        return model.features[-1]
    raise ValueError(model_name)


def _strip_classifier(model, model_name: str) -> int:
    """把分类头替换成 Identity，使 forward 直接返回倒数第二层的池化特征。

    返回特征维度，供 t-SNE 前确认。
    注意 SimpleCNN 的 Flatten 原本在 classifier 内部，替换时必须保留 Flatten，
    否则输出仍是 [B,128,4,4] 的 4 维张量，t-SNE 会报 dim 错误。
    """
    if model_name == 'simplecnn':
        dim = 128 * 4 * 4
        model.classifier = nn.Sequential(nn.Flatten(), nn.Identity())
    elif model_name == 'resnet18_cifar':
        dim = model.net.fc.in_features
        model.net.fc = nn.Identity()
    elif model_name == 'resnet18':
        dim = model.fc.in_features
        model.fc = nn.Identity()
    elif model_name == 'mobilenet_v2':
        dim = model.classifier.in_features
        model.classifier = nn.Identity()
    else:
        raise ValueError(model_name)
    return dim


def _denormalize(img: torch.Tensor, img_size: int) -> np.ndarray:
    """把归一化后的张量还原成 [0,1] 的 HWC numpy 图像，用于显示。"""
    mean = IMAGENET_MEAN if img_size == 224 else CIFAR10_MEAN
    std = IMAGENET_STD if img_size == 224 else CIFAR10_STD
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    img = img.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


class GradCAM:
    """自实现 Grad-CAM：对目标层注册前向/反向钩子，生成类别激活热力图。"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd = target_layer.register_forward_hook(self._fwd_hook)
        self._bwd = target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        # grad_out 是 (梯度对该层输出,) 元组，取第 0 个
        self.gradients = grad_out[0].detach()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()

    def __call__(self, x, class_idx=None):
        # 注意：这里不能用 torch.no_grad，Grad-CAM 需要对特征图求梯度
        self.model.eval()
        x = x.requires_grad_(True)
        out = self.model(x)
        if class_idx is None:
            class_idx = int(out.argmax(dim=1).item())
        self.model.zero_grad()
        out[0, class_idx].backward(retain_graph=False)
        # 通道权重 = 梯度在空间维度上的全局平均池化
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1,C,1,1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1,1,h,w]
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam[0, 0].cpu().numpy(), class_idx, out.detach().cpu()


def plot_confusion_matrix(result, data_root, device, log_dir, use_amp):
    model = load_model_from_ckpt(result['ckpt_path'], device)
    _, _, test_loader = get_dataloaders(
        data_root=data_root, batch_size=256, num_workers=8,
        seed=42, use_aug=False, img_size=result['img_size'])

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                preds = model(images).argmax(dim=1).cpu().numpy()
            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    cm = confusion_matrix(y_true, y_pred, normalize='true')  # 按行归一化 = 召回率
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=CIFAR10_CLASSES)
    disp.plot(ax=ax, cmap='Blues', values_format='.2f', colorbar=False)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'Normalized Confusion Matrix — {result["name"]}')
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_confusion_matrix.png'), dpi=150)
    plt.close()
    print('[ANALYZE] fig_confusion_matrix.png 已生成')


def plot_tsne(result, data_root, device, log_dir, use_amp, n_samples=2000):
    model = load_model_from_ckpt(result['ckpt_path'], device)
    dim = _strip_classifier(model, result['model'])
    _, _, test_loader = get_dataloaders(
        data_root=data_root, batch_size=256, num_workers=8,
        seed=42, use_aug=False, img_size=result['img_size'])

    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for images, lbls in test_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                f = model(images).float().cpu().numpy()
            feats.append(f)
            labels.extend(lbls.numpy())
            if sum(len(x) for x in feats) >= n_samples:
                break
    feats = np.concatenate(feats, 0)[:n_samples]
    labels = np.array(labels)[:n_samples]
    print(f'[ANALYZE] t-SNE 输入：{feats.shape} （特征维度 {dim}）')

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca',
                learning_rate='auto')
    emb = tsne.fit_transform(feats)

    plt.figure(figsize=(8, 7))
    scatter = plt.scatter(emb[:, 0], emb[:, 1], c=labels, cmap='tab10', s=8, alpha=0.7)
    handles, _ = scatter.legend_elements(num=10)
    plt.legend(handles, CIFAR10_CLASSES, loc='best', fontsize=8, ncol=2)
    plt.title(f't-SNE of Penultimate Features — {result["name"]}')
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_tsne.png'), dpi=150)
    plt.close()
    print('[ANALYZE] fig_tsne.png 已生成')


def _overlay(cam: np.ndarray, img: np.ndarray) -> np.ndarray:
    """把热力图上色后与原图 0.5/0.5 混合。"""
    cam = plt.cm.jet(cam)[..., :3]  # [h,w,3]
    img = img / 1.0
    return np.clip(0.5 * img + 0.5 * cam, 0, 1)


def plot_gradcam(result, data_root, device, log_dir, use_amp, n_per=4):
    model = load_model_from_ckpt(result['ckpt_path'], device)
    target = _get_target_layer(model, result['model'])
    _, _, test_loader = get_dataloaders(
        data_root=data_root, batch_size=1, num_workers=8,
        seed=42, use_aug=False, img_size=result['img_size'])

    cam_engine = GradCAM(model, target)
    correct, wrong = [], []
    try:
        for idx, (image, label) in enumerate(test_loader):
            if len(correct) >= n_per and len(wrong) >= n_per:
                break
            label = int(label.item())
            img_disp = image[0].detach().clone()  # 显示用副本，避免被反向传播污染
            cam_np, pred, out = cam_engine(image.to(device))
            ok = (pred == label)
            if ok and len(correct) < n_per:
                correct.append((img_disp, label, pred, cam_np))
            elif (not ok) and len(wrong) < n_per:
                wrong.append((img_disp, label, pred, cam_np))
    finally:
        cam_engine.remove()

    samples = correct + wrong
    n = len(samples)
    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5))
    if n == 1:
        axes = axes.reshape(2, 1)
    for i, (img_t, true_l, pred_l, cam_np) in enumerate(samples):
        img = _denormalize(img_t, result['img_size'])
        # 把低分辨率热力图双线性插值到原图尺寸，再上色混合
        cam_full = F.interpolate(
            torch.from_numpy(cam_np).unsqueeze(0).unsqueeze(0),
            size=img.shape[:2], mode='bilinear', align_corners=False
        ).squeeze().numpy()
        overlay = _overlay(cam_full, img)

        axes[0, i].imshow(img); axes[0, i].axis('off')
        axes[0, i].set_title(f'true={CIFAR10_CLASSES[true_l]}\n'
                             f'pred={CIFAR10_CLASSES[pred_l]}', fontsize=8)
        axes[1, i].imshow(overlay); axes[1, i].axis('off')
    axes[0, 0].set_ylabel('Original', fontsize=9)
    axes[1, 0].set_ylabel('Grad-CAM', fontsize=9)
    fig.suptitle(f'Grad-CAM — {result["name"]}  '
                 f'(cols 1-{n_per}: correct, cols {n_per+1}-{n}: wrong; '
                 f'top row: original, bottom row: heatmap)', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'fig_gradcam.png'), dpi=150)
    plt.close()
    print('[ANALYZE] fig_gradcam.png 已生成')


def main(results, log_dir, data_root, device, use_amp):
    # 选测试集准确率最高的模型做可解释性分析；缺失则按顺序取第一个
    scored = [r for r in results if r.get('test_acc') is not None]
    best = max(scored, key=lambda r: r['test_acc']) if scored else results[0]
    print(f'[ANALYZE] 选择最佳模型：{best["name"]}  test_acc={best["test_acc"]}')

    plot_confusion_matrix(best, data_root, device, log_dir, use_amp)
    plot_tsne(best, data_root, device, log_dir, use_amp)
    plot_gradcam(best, data_root, device, log_dir, use_amp)


if __name__ == '__main__':
    import argparse
    import json
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='./data')
    p.add_argument('--log-dir', default='./assets')
    p.add_argument('--best', default=None, help='指定组名（如 C），默认取 test_acc 最高')
    args = p.parse_args()

    with open(os.path.join(args.log_dir, 'summary.json'), encoding='utf-8') as f:
        data = json.load(f)
    groups = data['groups']
    if args.best:
        groups = [g for g in groups if g['key'] == args.best] or groups
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    main(groups, args.log_dir, args.data_root, device, use_amp)
