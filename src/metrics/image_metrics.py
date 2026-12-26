"""图像级指标：I-AUROC / I-AP / I-F1（判"有无缺陷"）。"""

from __future__ import annotations

import numpy as np

from .pixel_metrics import auroc, average_precision, best_f1


def image_metrics(image_scores: np.ndarray, labels: np.ndarray) -> dict:
    """图像级指标。

    image_scores: 每张图一个异常分（越大越异常）
    labels:       布尔数组，True = 异常图
    """
    s = np.asarray(image_scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    assert s.shape == y.shape, f"分数与标签长度不一致：{s.shape} vs {y.shape}"

    f1, th = best_f1(s, y)
    return {
        "image_auroc": auroc(s, y),
        "image_ap": average_precision(s, y),
        "image_f1": f1,
        "image_f1_threshold": th,
        "n_images": int(len(s)),
        "n_anomalous": int(y.sum()),
    }


def score_from_map(score_map: np.ndarray, topk_ratio: float = 0.01) -> float:
    """由像素分数图得到图像级分数：取分数最高的 top-k% 像素均值。

    比 max 更稳（抗单点噪声），比 mean 更敏感（不被大面积正常区稀释）。
    """
    flat = np.asarray(score_map, dtype=np.float64).ravel()
    k = max(1, int(len(flat) * topk_ratio))
    if k >= len(flat):
        return float(flat.mean())
    part = np.partition(flat, -k)[-k:]
    return float(part.mean())
