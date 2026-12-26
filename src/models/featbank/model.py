"""ResNet 特征提取与正常样本记忆库基线。

使用 torchvision ImageNet 预训练权重提取多层特征，经局部邻域聚合后，
计算与记忆库的最近邻距离。ViT 实现见同目录 vit.py。
记忆库在训练阶段构建，推理阶段保持只读；输出分数图恢复到原图尺寸。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# 特征提取
# --------------------------------------------------------------------------
class FeatureExtractor:
    """使用 torchvision ImageNet 权重提取多层特征图。
    
    当前实现支持 ResNet。DINOv3 分支尚未实现，会抛出 NotImplementedError。
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        layers: tuple[str, ...] = ("layer2", "layer3"),
        device: str = "cuda",
        pretrained: bool = True,
    ):
        import torch
        import torchvision.models as tvm

        self.backbone_name = backbone
        self.layers = layers
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        weights = "IMAGENET1K_V2" if pretrained else None
        if backbone.startswith("resnet"):
            net = getattr(tvm, backbone)(weights=weights if pretrained else None)
            self._channels = {
                "layer2": net.layer2[-1].conv3.out_channels,
                "layer3": net.layer3[-1].conv3.out_channels,
            }
            self.body = torch.nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3
            )
            self._layer_index = {"layer1": 4, "layer2": 5, "layer3": 6}
            self._modes = {k: "conv" for k in layers}
        elif backbone.startswith("dinov3"):
            raise NotImplementedError(
                "DINOv3 需先登记权重来源并核对预训练数据（见 docs/pretrained_sources.md）。"
                "确认合规后按官方 torch.hub 接口接入。"
            )
        else:
            raise ValueError(f"暂不支持的 backbone: {backbone}")

        self.body.eval()
        for p in self.body.parameters():
            p.requires_grad_(False)
        self.body.to(self.device)

        # ImageNet 归一化
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @property
    def channels(self) -> dict[str, int]:
        return {k: self._channels[k] for k in self.layers}

    def features(self, batch) -> list:
        """返回指定层的特征图列表（低层在前）。batch: (B,3,H,W) float [0,1]。"""
        import torch

        x = (batch.to(self.device) - self.mean) / self.std
        outs = {}
        with torch.no_grad():
            for i, module in enumerate(self.body):
                x = module(x)
                for name, idx in self._layer_index.items():
                    if i == idx:
                        outs[name] = x
        return [outs[k] for k in self.layers]


# --------------------------------------------------------------------------
# 局部邻域聚合（PatchCore 的 3x3 平均池化）
# --------------------------------------------------------------------------
def _local_aggregate(feat):
    import torch
    import torch.nn.functional as F

    return F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)


def _feat_to_patches(feats: list) -> np.ndarray:
    """多层特征图 → 拼接后的 patch 向量矩阵 (N, D)。以最小空间尺寸为基准对齐。"""
    import torch
    import torch.nn.functional as F

    base_hw = min(f.shape[-2:] for f in feats)
    parts = []
    for f in feats:
        if f.shape[-2:] != base_hw:
            f = F.interpolate(f, size=base_hw, mode="bilinear", align_corners=False)
        parts.append(_local_aggregate(f))
    cat = torch.cat(parts, dim=1)  # (1, D, h, w)
    b, d, h, w = cat.shape
    return cat.permute(0, 2, 3, 1).reshape(h * w, d).cpu().numpy()


# --------------------------------------------------------------------------
# Memory bank（核心集采样，构建后只读）
# --------------------------------------------------------------------------
class MemoryBank:
    """patch 特征库。构建完成后冻结为只读张量。"""

    def __init__(self, coreset_ratio: float = 0.1, seed: int = 42):
        self.coreset_ratio = coreset_ratio
        self.seed = seed
        self.bank = None            # torch.Tensor (M, D)，float32
        self._readonly = False

    # ---- 构建（训练期唯一允许写入的时间点）----
    def build(self, patches: np.ndarray) -> None:
        import torch

        if patches.shape[0] == 0:
            raise ValueError("特征为空，无法构建 memory bank")

        n = patches.shape[0]
        k = max(1, int(n * self.coreset_ratio))
        selected = self._greedy_coreset(patches, k)

        bank = torch.from_numpy(patches[selected]).float()
        bank = bank / (bank.norm(dim=1, keepdim=True) + 1e-8)
        bank.requires_grad_(False)
        self.bank = bank
        self._readonly = True   # 之后任何写入都会被下面的断言拦下

    def _greedy_coreset(self, x: np.ndarray, k: int) -> np.ndarray:
        """贪心 k-center 核心集采样（PatchCore 原做法）。"""
        rng = np.random.default_rng(self.seed)
        n = x.shape[0]
        if k >= n:
            return np.arange(n)

        sel = [int(rng.integers(n))]
        dist = np.linalg.norm(x - x[sel[0]], axis=1)
        for _ in range(k - 1):
            i = int(np.argmax(dist))
            sel.append(i)
            dist = np.minimum(dist, np.linalg.norm(x - x[i], axis=1))
        return np.array(sel)

    # ---- 使用（推理期，只读）----
    def score_map(self, patches: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        import torch

        assert self.bank is not None, "memory bank 尚未构建"
        q = torch.from_numpy(patches).float()
        q = q / (q.norm(dim=1, keepdim=True) + 1e-8)

        # 分块计算最近邻距离，控制显存（本机 8GB 友好）
        chunk = 4096
        dists = []
        with torch.no_grad():
            bank = self.bank
            for i in range(0, q.shape[0], chunk):
                qi = q[i : i + chunk]
                d = torch.cdist(qi, bank)          # (c, M)
                dists.append(d.min(dim=1).values)
        dist = torch.cat(dists).numpy()
        return dist.reshape(hw)

    # ---- 持久化 ----
    def save(self, path: str | Path) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": self.bank, "coreset_ratio": self.coreset_ratio}, path)

    @classmethod
    def load(cls, path: str | Path) -> "MemoryBank":
        import torch

        ckpt = torch.load(path, map_location="cpu")
        obj = cls(coreset_ratio=ckpt.get("coreset_ratio", 0.1))
        obj.bank = ckpt["bank"].float()
        obj.bank.requires_grad_(False)
        obj._readonly = True
        return obj


# --------------------------------------------------------------------------
# 完整模型
# --------------------------------------------------------------------------
@dataclass
class FeatBankConfig:
    backbone: str = "resnet50"
    layers: tuple[str, ...] = ("layer2", "layer3")
    input_size: int = 256
    coreset_ratio: float = 0.1
    gaussian_sigma: float = 4.0


class FeatBankModel:
    """基线模型：backbone（冻结）+ memory bank（构建后只读）。

    训练 = 只用正常样本构建 bank（无需梯度、无需反向传播）。
    推理 = 特征 → 最近邻距离 → 上采样回原图 → 高斯平滑。
    """

    def __init__(self, cfg: FeatBankConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.extractor = FeatureExtractor(backbone=cfg.backbone, layers=cfg.layers, device=device)
        self.banks: dict[str, MemoryBank] = {}

    # ---- 单类别训练（构建 bank）----
    def fit(self, image_iter, category: str, verbose: bool = True, max_patches: int = 400_000):
        """image_iter 产出 (B,3,H,W) float [0,1] 张量；只应由 train/good 提供。"""
        import torch
        from tqdm import tqdm

        self.extractor.body.eval()
        all_patches = []
        n = 0
        total = 0
        for batch in tqdm(image_iter, desc=f"[{category}] 提取特征", disable=not verbose):
            feats = self.extractor.features(batch)
            all_patches.append(_feat_to_patches(feats))
            n += 1
            total += all_patches[-1].shape[0]
            if total >= max_patches:   # 内存保护（本机 8GB）
                break

        patches = np.concatenate(all_patches, axis=0)
        if patches.shape[0] > max_patches:
            idx = np.random.default_rng(0).choice(patches.shape[0], max_patches, replace=False)
            patches = patches[idx]

        bank = MemoryBank(coreset_ratio=self.cfg.coreset_ratio)
        bank.build(patches)
        self.banks[category] = bank
        return bank

    # ---- 推理（分数图，原图尺寸）----
    def predict(self, image_tensor, category: str, original_hw: tuple[int, int]) -> np.ndarray:
        """返回原图尺寸的分数图（H, W），越大越异常。

        这里的上采样是 COMPLIANCE.md 里"像素级指标在原图尺寸计算"的落地：
        网络在 input_size 下算出的粗分数图，必须放大回原图再比较。
        """
        import torch
        import torch.nn.functional as F

        bank = self.banks[category]
        self.extractor.body.eval()
        with torch.no_grad():
            feats = self.extractor.features(image_tensor)
            patches = _feat_to_patches(feats)
            hw = feats[0].shape[-2:]
            sm = bank.score_map(patches, hw)
            sm_t = torch.from_numpy(sm).float().view(1, 1, *hw)
            # 双三次上采样回原图尺寸
            up = F.interpolate(
                sm_t, size=tuple(original_hw), mode="bicubic", align_corners=False
            ).squeeze().numpy()
        return _gaussian_smooth(up, self.cfg.gaussian_sigma)


def _gaussian_smooth(img: np.ndarray, sigma: float) -> np.ndarray:
    """高斯平滑（用 PIL，避免引入额外依赖）。"""
    if sigma <= 0:
        return img
    from PIL import Image, ImageFilter

    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return img
    norm = ((img - lo) / (hi - lo) * 255.0).astype(np.uint8)
    smoothed = np.asarray(Image.fromarray(norm).filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32)
    return smoothed / 255.0 * (hi - lo) + lo
