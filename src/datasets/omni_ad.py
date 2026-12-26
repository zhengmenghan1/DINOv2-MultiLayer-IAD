"""Omni-AD-30 数据集加载器。

训练加载器读取 <category>/train/good/ 中的正常图像。
开发集加载器默认不返回标签；label_mode=True 时提供评测用标签和掩码。

目录结构：
    <category>/train/good/*.png
    <category>/test/good/*.png
    <category>/test/<缺陷名或combined>/*.png
    <category>/ground_truth/<缺陷名或combined>/*.png
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def list_categories(data_root: str | os.PathLike) -> list[str]:
    """列出数据集中全部类别（按目录名排序，排除非类别条目）。"""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {root}")

    cats = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        # 一个合法类别必须含 train/good
        if (p / "train" / "good").is_dir():
            cats.append(p.name)
    if not cats:
        raise RuntimeError(f"{root} 下未找到任何含 train/good 的类别目录")
    return cats


def list_images(folder: str | os.PathLike) -> list[Path]:
    """列出目录下的图片，按文件名排序。"""
    d = Path(folder)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


@dataclass
class Sample:
    """一个样本：图像路径 + （可选的）mask 路径与标签。"""

    image_path: Path
    category: str
    defect_type: str          # "good" 表示无缺陷；"combined" 表示多缺陷混合
    mask_path: Path | None = None
    is_anomalous: bool | None = None   # 仅评测时需要；None 表示"未知/不可用"

    def __post_init__(self):
        if self.is_anomalous is None:
            self.is_anomalous = self.defect_type != "good"


@dataclass
class CategoryIndex:
    """单个类别的数据索引。"""

    name: str
    root: Path
    train_good: list[Path] = field(default_factory=list)
    test: list[Sample] = field(default_factory=list)

    @property
    def defect_types(self) -> list[str]:
        return sorted({s.defect_type for s in self.test if s.defect_type != "good"})

    def summary(self) -> dict:
        n_ng = sum(1 for s in self.test if s.is_anomalous)
        return {
            "category": self.name,
            "train_good": len(self.train_good),
            "test_good": len(self.test) - n_ng,
            "test_ng": n_ng,
            "defect_types": ",".join(self.defect_types),
        }


# --------------------------------------------------------------------------
# 索引构建
# --------------------------------------------------------------------------
def build_category_index(data_root: str | os.PathLike, category: str) -> CategoryIndex:
    """扫描单个类别，构建索引（只读，不修改任何文件）。"""
    root = Path(data_root) / category
    if not root.is_dir():
        raise FileNotFoundError(f"类别目录不存在: {root}")

    idx = CategoryIndex(name=category, root=root)

    # 训练集：仅 normal
    idx.train_good = list_images(root / "train" / "good")

    # 测试集（含标注，仅供 dev 评测/调阈值使用）
    test_root = root / "test"
    gt_root = root / "ground_truth"

    for sub in sorted(test_root.iterdir()) if test_root.is_dir() else []:
        if not sub.is_dir():
            continue
        defect_type = sub.name
        for img in list_images(sub):
            mask = None
            if defect_type != "good":
                # mask 与测试图同名，只在 ground_truth/<同名子目录> 下找
                cand = gt_root / defect_type / f"{img.stem}.png"
                if not cand.is_file():
                    # 少数数据集 mask 后缀可能不同，退化为同名不同后缀搜索
                    cand_dir = gt_root / defect_type
                    hits = [p for p in cand_dir.glob(f"{img.stem}.*")] if cand_dir.is_dir() else []
                    cand = hits[0] if hits else None
                mask = cand
            idx.test.append(
                Sample(
                    image_path=img,
                    category=category,
                    defect_type=defect_type,
                    mask_path=mask,
                )
            )

    return idx


def build_all_indexes(data_root: str | os.PathLike, categories=None) -> dict[str, CategoryIndex]:
    cats = list(categories) if categories else list_categories(data_root)
    return {c: build_category_index(data_root, c) for c in cats}


# --------------------------------------------------------------------------
# 训练集加载器（只有正常样本）
# --------------------------------------------------------------------------
class TrainGoodDataset:
    """训练集：只含正常样本。

    合规要点：路径硬编码为 <cat>/train/good，构造时校验目录名，
    从代码层面杜绝"误把测试集喂进训练"。
    """

    def __init__(self, indexes: dict[str, CategoryIndex], transform: Callable | None = None):
        self.transform = transform
        self.items: list[tuple[str, Path]] = []
        for cat, idx in indexes.items():
            # 二次校验：索引里不该混入 test 路径
            for p in idx.train_good:
                assert "train" in p.parts and "test" not in p.parts, f"训练集混入非训练路径: {p}"
                self.items.append((cat, p))

        # 类别 -> 连续 id（多类别单模型训练需要）
        self.categories = sorted(indexes.keys())
        self.cat2id = {c: i for i, c in enumerate(self.categories)}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        cat, path = self.items[i]
        img = _read_image(path)
        if self.transform is not None:
            img = self.transform(img)
        return {"image": img, "category": cat, "label": self.cat2id[cat], "path": str(path)}

    def category_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for cat, _ in self.items:
            out[cat] = out.get(cat, 0) + 1
        return out


# --------------------------------------------------------------------------
# 开发测试集加载器（含标注；仅用于评测与调阈值）
# --------------------------------------------------------------------------
class DevDataset:
    """开发测试集。默认隐藏标签，需显式开启；训练流程不会读取该集合。"""

    def __init__(
        self,
        indexes: dict[str, CategoryIndex],
        transform: Callable | None = None,
        include_good: bool = True,
        reveal_labels: bool = False,
    ):
        self.transform = transform
        self.reveal_labels = reveal_labels
        self.items: list[Sample] = []
        for _cat, idx in indexes.items():
            for s in idx.test:
                if not include_good and not s.is_anomalous:
                    continue
                self.items.append(s)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        s = self.items[i]
        img = _read_image(s.image_path)
        out = {"image": img, "category": s.category, "path": str(s.image_path)}
        if self.transform is not None:
            out["image"] = self.transform(out["image"])
        if self.reveal_labels:
            # 仅评测阶段可用；训练循环不得触达此分支
            out["is_anomalous"] = s.is_anomalous
            out["defect_type"] = s.defect_type
            out["mask_path"] = str(s.mask_path) if s.mask_path else None
        return out


def iter_masks(samples: list[Sample]) -> Iterator[np.ndarray]:
    """按需流式读取 mask（内存友好）。"""
    for s in samples:
        if s.mask_path and s.mask_path.is_file():
            yield np.array(_read_image(s.mask_path))
        else:
            yield np.zeros((1, 1), dtype=np.uint8)


# --------------------------------------------------------------------------
# 图像读取（延迟导入 PIL，便于无依赖环境下做纯统计）
# --------------------------------------------------------------------------
def _read_image(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB") if im.mode not in ("RGB", "L") else im.copy()
