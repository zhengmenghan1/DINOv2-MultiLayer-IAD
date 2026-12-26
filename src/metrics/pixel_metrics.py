"""像素级指标：P-AUROC / P-AP / P-F1 / P-AUPRO。

评测约束：
   像素级指标在原图尺寸上计算。
   网络输入可以是 256×256，但输出的分数图必须先上采样回原图尺寸，
   再与 GT mask 逐像素比较。本模块的所有函数都要求
   score_map.shape == mask.shape（形状不一致直接报错，不做隐式缩放）。
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """返回平均秩（1-based），正确处理并列值（不依赖 scipy）。"""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC（正类=异常=1）。基于秩，O(n log n)，对并列取平均秩。"""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(scores.astype(np.float64))
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """PR 曲线下面积（sklearn.metrics.average_precision_score 同口径）。"""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, l = scores[order], labels[order]
    tp = np.cumsum(l)
    fp = np.cumsum(~l)
    # 只在分数变化处取阈值点
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    prec = tp[idx] / np.maximum(tp[idx] + fp[idx], EPS)
    rec = tp[idx] / n_pos
    prec = np.r_[0.0, prec]
    rec = np.r_[0.0, rec]
    return float(np.sum(np.diff(rec) * prec[1:]))


def best_f1(scores: np.ndarray, labels: np.ndarray, n_thresholds: int = 500) -> tuple[float, float]:
    """在阈值上取最大 F1，返回 (best_f1, best_threshold)。"""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == len(labels):
        return float("nan"), float("nan")
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        # 所有分数相同：阈值失效，等价于"全部判为异常"，此时无漏检、只有假阳
        n_neg = len(labels) - n_pos
        f1 = 2 * n_pos / (2 * n_pos + n_neg)
        return float(f1), float(lo)
    ths = np.linspace(lo, hi, n_thresholds)
    best, best_th = 0.0, float(lo)
    for th in ths:
        pred = scores >= th
        tp = int(np.count_nonzero(pred & labels))
        if tp == 0:
            continue
        fp = int(np.count_nonzero(pred & ~labels))
        fn = n_pos - tp
        f1 = 2 * tp / (2 * tp + fp + fn)
        if f1 > best:
            best, best_th = float(f1), float(th)
    return best, best_th


# --------------------------------------------------------------------------
# PRO / AUPRO
# --------------------------------------------------------------------------
def _label_regions(mask: np.ndarray) -> np.ndarray:
    """连通域标注（4-邻域）。优先 scipy，缺失时退化为纯 numpy 实现。"""
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.int32)
    try:
        from scipy import ndimage

        return ndimage.label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))[0].astype(np.int32)
    except Exception:
        return _label_regions_numpy(mask)


def _label_regions_numpy(mask: np.ndarray) -> np.ndarray:
    """纯 numpy 的连通域（BFS 洪泛），仅在无 scipy 时使用。"""
    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and lab[y, x] == 0:
                cur += 1
                stack = [(y, x)]
                lab[y, x] = cur
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = cur
                            stack.append((ny, nx))
    return lab


def pro_curve(
    scores: np.ndarray, mask: np.ndarray, n_thresholds: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """计算 PRO 曲线的 (fpr, mean_overlap)。

    PRO = 每个缺陷连通域被检出的像素比例，对全部连通域取平均；
    fpr 为全图负样本像素中被判为异常的比例。
    """
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(mask).astype(bool)
    assert scores.shape == mask.shape, (
        f"分数图与 mask 形状必须一致（原图尺寸）：{scores.shape} vs {mask.shape}"
    )

    regions = _label_regions(mask)
    n_regions = int(regions.max())
    if n_regions == 0:
        return np.array([]), np.array([])

    neg = ~mask
    n_neg = int(neg.sum())
    if n_neg == 0:
        return np.array([]), np.array([])

    # 阈值从高到低扫描（分数高→低），阈值点取分位数以控制耗时
    qs = np.linspace(0, 100, n_thresholds)
    ths = np.unique(np.percentile(scores, qs))[::-1]

    fprs, overlaps = [], []
    flat_reg = regions.ravel()
    flat_s = scores.ravel()
    flat_m = mask.ravel()

    region_idx = [flat_reg == r for r in range(1, n_regions + 1)]
    region_size = np.array([ri.sum() for ri in region_idx], dtype=np.float64)

    for th in ths:
        pred = flat_s >= th
        # 全图 FPR
        fp = int(np.count_nonzero(pred & ~flat_m))
        fprs.append(fp / n_neg)
        # 每个连通域的检出率，对"区域大小"加权取平均（大缺陷权重更大）
        per_region = np.array(
            [np.count_nonzero(pred[ri]) / max(sz, 1.0) for ri, sz in zip(region_idx, region_size)]
        )
        overlaps.append(float(np.average(per_region, weights=region_size)))

    return np.asarray(fprs), np.asarray(overlaps)


def aupru(
    scores: np.ndarray,
    mask: np.ndarray,
    max_fpr: float = 0.3,
    n_thresholds: int = 200,
) -> float:
    """AUPRO：在 FPR ≤ max_fpr 区间内对 PRO 曲线积分并归一化到 [0,1]。"""
    fprs, overlaps = pro_curve(scores, mask, n_thresholds=n_thresholds)
    if len(fprs) == 0:
        return float("nan")
    # 按 fpr 排序并保证单调
    order = np.argsort(fprs)
    fprs, overlaps = fprs[order], overlaps[order]
    keep = fprs <= max_fpr
    if keep.sum() < 2:
        return float("nan")
    f, o = fprs[keep], overlaps[keep]
    f = np.r_[0.0, f, max_fpr]
    o = np.r_[o[0], o, np.interp(max_fpr, fprs, overlaps)]
    # numpy 2.x 把 trapz 改名为 trapezoid
    trapz = getattr(np, "trapezoid", None) or np.trapz
    area = trapz(o, f) / max_fpr
    return float(np.clip(area, 0.0, 1.0))


# --------------------------------------------------------------------------
# 单图入口
# --------------------------------------------------------------------------
def pixel_scores_for_image(score_map: np.ndarray, mask: np.ndarray) -> dict:
    """单张图的像素级指标。score_map 与 mask 必须同为原图尺寸。"""
    sm = np.asarray(score_map, dtype=np.float64)
    mk = np.asarray(mask).astype(bool)
    assert sm.shape == mk.shape, f"必须在原图尺寸上比较：{sm.shape} vs {mk.shape}"
    if mk.sum() == 0:
        return {"auroc": float("nan"), "ap": float("nan"), "f1": float("nan"), "aupru": float("nan")}
    f1, _ = best_f1(sm.ravel(), mk.ravel())
    return {
        "auroc": auroc(sm.ravel(), mk.ravel()),
        "ap": average_precision(sm.ravel(), mk.ravel()),
        "f1": f1,
        "aupru": aupru(sm, mk),
    }


# --------------------------------------------------------------------------
# 数据集级（把全数据集像素池化统计，与常见 benchmark 口径一致）
# --------------------------------------------------------------------------
def pixel_metrics_dataset(
    score_maps: list[np.ndarray],
    masks: list[np.ndarray],
    max_fpr: float = 0.3,
    max_pixels: int = 20_000_000,
    seed: int = 42,
) -> dict:
    """对一个类别/数据集计算像素级指标。

    做法（与多数 IAD benchmark 一致）：
      - AUROC/AP/F1：把所有图的所有像素池化后统一计算；
      - AUPRO：逐图算 PRO 后按图平均（PRO 本身是 per-region 的，不能跨图池化）。
    像素过多时按固定随机种子下采样，保证可复现。
    """
    assert len(score_maps) == len(masks)
    pooled_s, pooled_m = [], []
    aupru_list = []
    rng = np.random.default_rng(seed)

    total = 0
    for sm, mk in zip(score_maps, masks):
        sm = np.asarray(sm, dtype=np.float64)
        mk = np.asarray(mk).astype(bool)
        assert sm.shape == mk.shape, f"尺寸不一致：{sm.shape} vs {mk.shape}"
        total += sm.size
        pooled_s.append(sm.ravel())
        pooled_m.append(mk.ravel())
        if mk.sum() > 0:
            aupru_list.append(aupru(sm, mk, max_fpr=max_fpr))

    s_all = np.concatenate(pooled_s)
    m_all = np.concatenate(pooled_m)

    if total > max_pixels:  # 内存保护
        idx = rng.choice(total, size=max_pixels, replace=False)
        s_all, m_all = s_all[idx], m_all[idx]

    f1, th = best_f1(s_all, m_all)
    return {
        "pixel_auroc": auroc(s_all, m_all),
        "pixel_ap": average_precision(s_all, m_all),
        "pixel_f1": f1,
        "pixel_f1_threshold": th,
        "pixel_aupru": float(np.nanmean(aupru_list)) if aupru_list else float("nan"),
        "n_images": len(score_maps),
        "n_pixels": int(total),
    }
