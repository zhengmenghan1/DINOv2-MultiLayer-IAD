"""将异常分数图转换为原图坐标下的多边形。

使用预先标定的阈值生成二值掩码，执行形态学处理和小区域过滤，
再提取、简化轮廓。阈值及区域参数由调用方提供，推理时不读取标注。
连续分数图的保存与指标计算由 src/platform/result_json.py 处理。
"""

from __future__ import annotations

import numpy as np


def polygons_from_mask(
    mask: np.ndarray,
    min_area: int = 0,
    approx_eps_ratio: float = 0.0,
) -> list[list[float]]:
    """二值 mask → 多边形顶点列表（原图像素坐标，扁平 [x0,y0,x1,y1,...]）。

    min_area      过滤掉面积小于该值的连通域（像素数）。噪声斑点主要靠它清掉。
    approx_eps_ratio
                  多边形简化强度，占周长的比例（0 = 不简化，保留原始轮廓点）。
                  平台对坐标数量没有明示限制，但过长的列表会拖慢后处理，
                  0.002~0.005 通常既省字节又不掉 IoU。
    """
    import cv2

    m = np.ascontiguousarray(np.asarray(mask).astype(np.uint8))
    if m.ndim != 2:
        raise ValueError(f"mask 必须是二维，收到 {m.shape}")

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[list[float]] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area:
            continue
        if approx_eps_ratio > 0:
            peri = float(cv2.arcLength(c, True))
            eps = approx_eps_ratio * peri
            if eps > 0:
                c = cv2.approxPolyDP(c, eps, True)
        pts = c.reshape(-1, 2).astype(float)
        if pts.shape[0] < 3:
            # 退化成一个点或一条线：平台要求 polygon，无法表达 → 丢弃
            continue
        out.append([float(v) for xy in pts for v in xy])
    return out


def score_map_to_polygons(
    score_map: np.ndarray,
    threshold: float,
    min_area: int = 0,
    open_ksize: int = 0,
    close_ksize: int = 0,
    approx_eps_ratio: float = 0.002,
) -> list[list[float]]:
    """原图尺寸分数图 → 多边形列表。
    
    score_map   必须是原图尺寸（赛题口径）。调用方负责先上采样。
    threshold   阈值，来自逐类标定（configs/per_class.yaml）
    open_ksize  先开后闭的形态学核（0 = 跳过）。
                开运算去孤立噪点，闭运算补内部空洞 —— 两者都直接影响 F1。
    """
    import cv2

    s = np.asarray(score_map, dtype=np.float32)
    if s.ndim != 2:
        raise ValueError(f"score_map 必须是二维，收到 {s.shape}")

    m = (s >= threshold).astype(np.uint8)
    if open_ksize and open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if close_ksize and close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    return polygons_from_mask(m, min_area=min_area,
                              approx_eps_ratio=approx_eps_ratio)


def rasterize(polygons: list[list[float]], hw: tuple[int, int]) -> np.ndarray:
    """多边形列表 → 二值 mask。用于本地验证"多边形往返"丢了多少精度。"""
    import cv2

    h, w = hw
    out = np.zeros((h, w), dtype=np.uint8)
    for flat in polygons:
        pts = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 3:
            continue
        cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 1)
    return out.astype(bool)


def f1_of_masks(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """单张图的像素 F1（返回 f1, precision, recall）。"""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return f1, prec, rec
