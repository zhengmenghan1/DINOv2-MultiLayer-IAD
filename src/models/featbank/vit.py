"""冻结 ViT 特征提取与正常样本记忆库。

DINOv2 提供多层 patch 特征，记忆库用于最近邻距离计算。
同目录 model.py 提供 ResNet 基线实现。
主干权重须来自通用图像预训练，不能使用工业异常检测数据预训练权重
（见 COMPLIANCE.md A5）。
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

# 默认使用多层融合，以兼顾不同尺度的特征信息。
DINO_LAYERS_DEFAULT = (2, 5, 8, 11)


def nn_distance(q, bank, chunk: int = 2048):
    """计算查询 (N,D) 到记忆库 (M,D) 的最近邻欧氏距离。

    输入已做 L2 归一化，使用 ||q-b||² = 2-2(q·b) 转换为矩阵乘。
    查询按 chunk 分块，以限制中间矩阵的显存占用，并转换到 bank.dtype。
    开方前将舍入产生的负值截断到零，避免 NaN。
    """
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, q.shape[0], chunk):
            qc = q[i:i + chunk].to(bank.dtype)
            sim = qc @ bank.t()
            d = torch.sqrt(torch.clamp(2.0 - 2.0 * sim, min=0.0))
            out.append(d.amin(dim=1))
    return torch.cat(out)

# 已登记的 ViT 主干（均合规：通用图像预训练）
BACKBONES_VIT = {
    "vit_small_patch14_dinov2.lvd142m": "DINOv2 ViT-S/14（LVD-142M 通用图像自监督）",
    "vit_small_patch14_reg4_dinov2.lvd142m": "DINOv2 ViT-S/14 + register",
    "vit_base_patch14_reg4_dinov2.lvd142m": "DINOv2 ViT-B/14 + register",
    "vit_small_patch16_dinov3.lvd1689m": "DINOv3 ViT-S/16（官方权重，timm 复刻实现）",
}


class ViTFeatureExtractor:
    """timm ViT 主干 → 多层 patch 特征（逐层 L2 归一化后沿通道拼接）。

    预处理和特征拼接方式与训练、推理两侧保持一致。

    ``square`` 模式将图像缩放到正方形；正式推理流程可使用保长宽比模式。
    DINOv3 通过 timm 加载时依赖对应架构实现，使用前应确认权重与实现匹配。
    """

    def __init__(
        self,
        backbone: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        layers: tuple[int, ...] = DINO_LAYERS_DEFAULT,
        image_size: int = 518,
        device: str = "cuda",
        resize_mode: str = "square",
        half: bool | None = None,
    ):
        import timm
        import torch

        if backbone not in BACKBONES_VIT:
            raise ValueError(f"未登记的 ViT 主干: {backbone}\n可选：{list(BACKBONES_VIT)}")
        if resize_mode not in ("square", "long_side"):
            raise ValueError(f"resize_mode 只能是 square / long_side，收到 {resize_mode}")

        self.backbone_name = backbone
        self.layers = list(layers)
        self.image_size = int(image_size)
        self.resize_mode = resize_mode
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.model = (
            timm.create_model(backbone, pretrained=True, num_classes=0,
                              img_size=self.image_size,
                              dynamic_img_size=(resize_mode == "long_side"))
            .to(self.device).eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

        # CUDA 默认使用 fp16，CPU 使用 fp32。
        # 开关优先级为显式 half 参数、OMNIAD_FORCE_FP32 环境变量、设备默认值。
        if half is None:
            half = (self.device.type == "cuda"
                    and os.environ.get("OMNIAD_FORCE_FP32") != "1")
        self.half = bool(half) and self.device.type == "cuda"
        if self.half:
            # 将模型权重转换为 fp16，前向同时使用 autocast。
            self.model = self.model.half()

        pe = getattr(self.model, "patch_embed", None)
        self.patch = int(getattr(pe, "patch_size", (14,))[0]) if pe is not None else 14
        if self.resize_mode == "square" and self.image_size % self.patch != 0:
            raise ValueError(
                f"square 模式下 image_size={self.image_size} 必须是 patch={self.patch} "
                "的整数倍，否则位置编码会被插值、实验结果不可比"
            )
        self.grid = self.image_size // self.patch if self.resize_mode == "square" else None

    # 正方形输入预处理。
    @staticmethod
    def build_transform(image_size: int):
        import torchvision.transforms as T

        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    # 按 resize_mode 计算目标尺寸。
    def target_hw(self, W: int, H: int) -> tuple[int, int]:
        """按 resize_mode 计算目标 (W,H)。
        
        square 使用固定 S×S；long_side 按比例缩放，短边取最接近的 patch 倍数。
        """
        if self.resize_mode == "square":
            return self.image_size, self.image_size
        scale = self.image_size / max(W, H)
        tw = max(self.patch, int(round(W * scale / self.patch)) * self.patch)
        th = max(self.patch, int(round(H * scale / self.patch)) * self.patch)
        return tw, th

    def preprocess(self, image):
        """PIL 图 → (3,h,w) 张量，按 resize_mode 处理。
        
        尺寸已等于目标时跳过 resize，避免重复复制图像数据。
        跳过与执行在像素上逐位等价（同尺寸 BILINEAR 是恒等映射）。
        """
        from PIL import Image as _Image
        import torchvision.transforms.functional as TF

        W, H = image.size
        tw, th = self.target_hw(W, H)
        # RGB 图像无需重复转换，避免整图复制；L、RGBA、P 等模式仍需转换。
        if image.mode != "RGB":
            image = image.convert("RGB")
        if (W, H) != (tw, th):
            image = image.resize((tw, th), _Image.BILINEAR)
        x = TF.to_tensor(image)
        return TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # ---- 前向（全程冻结）----
    def _forward_intermediates(self, x):
        """提取指定层的中间特征；CUDA 半精度路径使用 autocast。"""
        import torch

        if self.half:
            # 前向使用 CUDA autocast，各算子的计算精度由 PyTorch 策略决定。
            with torch.autocast("cuda", dtype=torch.float16):
                return self.model.forward_intermediates(
                    x.to(self.device).half(), indices=self.layers,
                    return_prefix_tokens=False, norm=True,
                    output_fmt="NCHW", intermediates_only=True)
        return self.model.forward_intermediates(
            x.to(self.device), indices=self.layers, return_prefix_tokens=False,
            norm=True, output_fmt="NCHW", intermediates_only=True)

    def _fallback_to_fp32(self) -> None:
        """出现非有限特征值时，从本地权重缓存重建 fp32 主干。

        当前实例随后保持 fp32；共享此提取器的类别也使用该精度。
        """
        import timm

        print("[warn] 半精度特征出现非有限值，切换为 fp32 重算", flush=True)
        self.half = False
        self.model = (
            timm.create_model(self.backbone_name, pretrained=True, num_classes=0,
                              img_size=self.image_size,
                              dynamic_img_size=(self.resize_mode == "long_side"))
            .to(self.device).eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

    def features(self, x):
        """x: (B,3,S,S) → ((B, h*w, D), (h, w))"""
        import torch
        import torch.nn.functional as F

        def _fuse(feats):
            if not isinstance(feats, (list, tuple)):
                feats = [feats]
            parts = []
            for f in feats:
                b, c, h, w = f.shape
                parts.append(
                    F.normalize(f.reshape(b, c, h * w).permute(0, 2, 1), p=2, dim=-1))
            return (torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]), feats

        with torch.inference_mode():
            out, feats = _fuse(self._forward_intermediates(x))
            # 检查最大特征值并触发 fp32 回退，避免生成完整 isfinite 数组。
            if self.half and not math.isfinite(float(out.amax())):
                self._fallback_to_fp32()
                out, feats = _fuse(self._forward_intermediates(x))
            return out, (feats[-1].shape[2], feats[-1].shape[3])

    def patches(self, image, per_image_cap: int | None = None, seed: int = 0):
        """单张 PIL 图 → ((N,D) numpy, (h,w))。可选每图随机截断。"""
        x = self.preprocess(image)
        feats, (h, w) = self.features(x.unsqueeze(0).to(self.device))
        p = feats[0].float().cpu().numpy()
        if per_image_cap is not None and p.shape[0] > per_image_cap:
            idx = np.random.default_rng(seed).choice(p.shape[0], per_image_cap, replace=False)
            p = p[idx]
        return p, (h, w)


class PatchBank:
    """正常样本 patch 特征库，构建后在推理中只读使用。

    random 使用固定种子随机抽样；kmeans 使用 MiniBatchKMeans 质心。
    bank_size 指定目标容量，实际容量受候选特征数量限制。
    """

    def __init__(self, bank_size: int = 8192, method: str = "random", seed: int = 0):
        if method not in ("random", "kmeans"):
            raise ValueError(f"未知 method: {method}")
        self.bank_size = int(bank_size)
        self.method = method
        self.seed = seed
        self.bank = None

    def build(self, patches: np.ndarray, verbose: bool = False) -> "PatchBank":
        import torch

        x = np.asarray(patches, dtype=np.float32)
        if x.shape[0] == 0:
            raise ValueError("特征为空，无法建库")
        m = min(self.bank_size, x.shape[0])

        if self.method == "random":
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(x.shape[0], m, replace=False)
            centers = x[idx]
            if verbose:
                print(f"    [bank] {x.shape[0]} patches --随机抽取--> {m}", flush=True)
        else:
            from sklearn.cluster import MiniBatchKMeans

            if verbose:
                print(f"    [bank] {x.shape[0]} patches → kmeans k={m}（构建中）…",
                      flush=True)
            km = MiniBatchKMeans(n_clusters=m, batch_size=8192, n_init=1,
                                 max_iter=30, random_state=self.seed)
            km.fit(x)
            centers = np.ascontiguousarray(km.cluster_centers_, dtype=np.float32)

        bank = torch.from_numpy(np.ascontiguousarray(centers, dtype=np.float32))
        bank = bank / (bank.norm(dim=1, keepdim=True) + 1e-8)
        bank.requires_grad_(False)
        self.bank = bank
        return self

    def to(self, device) -> "PatchBank":
        if self.bank is not None:
            self.bank = self.bank.to(device)
        return self

    def score_map(self, patches: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        """返回形状为 (h,w) 的最近邻距离图。
        
        与 BankRunner.predict 共用 nn_distance，查询特征在 fp32 中归一化，
        矩阵乘精度由 bank.dtype 决定；结果转为 fp32 后交给 numpy。
        """
        import torch

        assert self.bank is not None, "bank 尚未构建"
        q = torch.from_numpy(np.ascontiguousarray(patches, dtype=np.float32))
        q = q / (q.norm(dim=1, keepdim=True) + 1e-8)
        q = q.to(self.bank.device)
        d = nn_distance(q, self.bank)
        return d.float().cpu().numpy().reshape(hw)

    def save(self, path: str | Path, **meta) -> None:
        import torch

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": self.bank.cpu(), "bank_size": self.bank_size,
                    "method": self.method, **meta}, p)

    @classmethod
    def load(cls, path: str | Path) -> tuple["PatchBank", dict]:
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(bank_size=ck.get("bank_size", 8192), method=ck.get("method", "random"))
        obj.bank = ck["bank"].float()
        obj.bank.requires_grad_(False)
        return obj, {k: v for k, v in ck.items() if k != "bank"}
