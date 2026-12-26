"""统一的图像读取入口。

通过 np.fromfile 和 cv2.imdecode 兼容 Windows 中文路径，
提供 RGB 图像和布尔掩码读取接口。原图解码开销与网络输入尺寸分开考虑。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def imread_cv2(path: str | Path, flag: int | None = None):
    """cv2 读图，兼容中文路径。返回 BGR ndarray 或 None。"""
    import cv2

    if flag is None:
        flag = cv2.IMREAD_COLOR
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flag)


def imread_rgb(path: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
    """读取 RGB uint8 数组和原图 (W,H)；解码失败时抛出异常。

    通道转换使用 cv2.cvtColor，避免切片后复制大图数组。
    """
    import cv2

    bgr = imread_cv2(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"解码失败：{path}")
    h, w = bgr.shape[:2]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h)


def read_mask(path: str | Path) -> np.ndarray:
    """将标注掩码读取为布尔数组，仅供评测使用（见 COMPLIANCE.md A4）。"""
    bgr = imread_cv2(path, 0)
    if bgr is None:
        from PIL import Image

        with Image.open(path) as m:
            return np.array(m.convert("L")) > 0
    return bgr > 0
