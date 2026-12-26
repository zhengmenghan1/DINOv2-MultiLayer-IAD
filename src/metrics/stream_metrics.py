"""通过增量直方图估计像素级 AUROC、AP 和最优 F1。

逐图累积分数与标签的联合直方图，避免保存整个数据集的原图尺寸分数图。
默认使用 8192 个分箱；近似误差受分数范围、分箱数量和数据分布影响。
本模块不保存连通域信息，因此不计算 AUPRO；AUPRO 实现见 aupro.py。
"""

from __future__ import annotations

import numpy as np

# numpy 2.x 把 trapz 改名为 trapezoid；镜像内是 numpy 1.26（只有 trapz）
trapz = getattr(np, "trapezoid", None) or np.trapz


class StreamingPixelMetrics:
    """增量累积像素级指标。

    用法::

        sm = StreamingPixelMetrics(lo=-2.0, hi=4.0)
        for score_map, mask in stream:      # mask=None 表示整图正常
            sm.update(score_map, mask)
        sm.compute()                        # -> {auroc, ap, f1, ...}
    """

    def __init__(self, lo: float = -2.0, hi: float = 4.0, n_bins: int = 8192):
        if hi <= lo:
            raise ValueError(f"hi 必须大于 lo：lo={lo}, hi={hi}")
        self.lo = float(lo)
        self.hi = float(hi)
        self.n_bins = int(n_bins)
        self.pos = np.zeros(self.n_bins, dtype=np.int64)
        self.neg = np.zeros(self.n_bins, dtype=np.int64)

        # 统计量（用于报告可信度）
        self.n_images = 0
        self.n_px = 0
        self.n_pos_px = 0
        self.n_below = 0
        self.n_above = 0
        self.n_nan = 0

    # ------------------------------------------------------------------ #
    def update(self, score_map: np.ndarray, mask: np.ndarray | None = None) -> None:
        """累积一张图像的像素分数和标签。
        
        score_map 使用原图尺寸；mask 与其形状一致，None 表示全部像素正常。
        """
        s = np.asarray(score_map, dtype=np.float64).ravel()
        if mask is None:
            lab = np.zeros(s.shape, dtype=bool)
        else:
            lab = np.asarray(mask).astype(bool).ravel()
            if lab.shape != s.shape:
                raise ValueError(
                    f"分数图与 mask 尺寸不一致（{s.shape} vs {lab.shape}）"
                    "→ 违反原图尺寸计算规则"
                )

        nan = ~np.isfinite(s)
        if nan.any():
            self.n_nan += int(nan.sum())
            s = np.where(nan, self.lo, s)

        self.n_below += int((s < self.lo).sum())
        self.n_above += int((s > self.hi).sum())

        idx = (s - self.lo) * (self.n_bins / (self.hi - self.lo))
        idx = np.clip(idx.astype(np.int64), 0, self.n_bins - 1)

        self.pos += np.bincount(idx[lab], minlength=self.n_bins)
        self.neg += np.bincount(idx[~lab], minlength=self.n_bins)

        self.n_images += 1
        self.n_px += int(s.size)
        self.n_pos_px += int(lab.sum())

    # ------------------------------------------------------------------ #
    def compute(self) -> dict:
        total_pos = int(self.pos.sum())
        total_neg = int(self.neg.sum())
        base = {
            "n_images": self.n_images,
            "n_px": self.n_px,
            "n_pos_px": self.n_pos_px,
            "clip_low_ratio": self.n_below / max(1, self.n_px),
            "clip_high_ratio": self.n_above / max(1, self.n_px),
            "nan_ratio": self.n_nan / max(1, self.n_px),
        }
        if total_pos == 0 or total_neg == 0:
            base.update({"pixel_auroc": float("nan"), "pixel_ap": float("nan"),
                         "pixel_f1": float("nan"), "pixel_f1_threshold": float("nan")})
            return base

        # 判定规则：score >= 阈值 → 预测为异常。
        # cum_*[i] 表示"阈值取第 i 箱下界"时的 TP/FP（含本箱到最高箱）。
        # 箱索引升序 ⇒ 阈值升序 ⇒ FPR 递减；而 AUROC/AP 的公式要求按
        # 阈值降序 / FPR 升序排列，所以这里整体翻转一次。
        cum_pos = np.cumsum(self.pos[::-1])[::-1].astype(np.float64)
        cum_neg = np.cumsum(self.neg[::-1])[::-1].astype(np.float64)
        tp = cum_pos[::-1]
        fp = cum_neg[::-1]

        fn = total_pos - tp
        fpr = fp / total_neg
        tpr = tp / total_pos
        prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp),
                       where=(2 * tp + fp + fn) > 0)

        # AUROC：FPR 升序上梯形积分，两端补 (0,0)/(1,1)
        f = np.concatenate([[0.0], fpr, [1.0]])
        t = np.concatenate([[0.0], tpr, [1.0]])
        auroc = float(trapz(t, f))

        # AP：阶梯式定义 AP = Σ (R_n − R_{n−1}) · P_n（与 sklearn 一致）
        dr = np.diff(np.concatenate([[0.0], tpr]))
        ap = float(np.sum(dr * prec))

        i_best = int(np.argmax(f1))
        bin_width = (self.hi - self.lo) / self.n_bins
        # 2026-09-13 修复镜像错位：tp[i_best] 对应阈值 = lo+(N-1-i_best)*w = hi-(i_best+1)*w
        # （旧版写成 lo+i_best*w，报告的阈值是镜像值；F1/AUROC/AP 数值不受影响）
        thr = self.hi - (i_best + 1) * bin_width

        base.update({
            "pixel_auroc": auroc,
            "pixel_ap": ap,
            "pixel_f1": float(f1[i_best]),
            "pixel_f1_threshold": float(thr),
        })
        return base

    # ------------------------------------------------------------------ #
    def curve(self) -> dict:
        """返回阈值、F1、precision 和 recall 数组，供开发集阈值标定。
        
        除了最优 F1，还可检查阈值附近的指标变化，评估工作点的敏感性。
        开发集上的稳定区间不能保证隐藏测试集表现一致。
        """
        total_pos = int(self.pos.sum())
        total_neg = int(self.neg.sum())
        if total_pos == 0 or total_neg == 0:
            return {"threshold": np.array([]), "f1": np.array([]),
                    "precision": np.array([]), "recall": np.array([])}

        cum_pos = np.cumsum(self.pos[::-1])[::-1].astype(np.float64)
        cum_neg = np.cumsum(self.neg[::-1])[::-1].astype(np.float64)
        tp = cum_pos[::-1]
        fp = cum_neg[::-1]
        fn = total_pos - tp

        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = tp / total_pos
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp),
                       where=(2 * tp + fp + fn) > 0)

        bin_width = (self.hi - self.lo) / self.n_bins
        # tp/fp 按阈值降序排列，第 j 项对应 hi-(j+1)*bin_width。
        thr = self.hi - (np.arange(self.n_bins) + 1) * bin_width
        return {"threshold": thr, "f1": f1, "precision": prec, "recall": rec}


# ---------------------------------------------------------------------- #
def _selfcheck() -> int:
    """与精确实现交叉验证：同一批随机数据，直方图版 vs 全量版。"""
    from .pixel_metrics import auroc as ap_auroc
    from .pixel_metrics import average_precision as ap_ap
    from .pixel_metrics import best_f1 as ap_f1

    rng = np.random.default_rng(20260912)
    worst = {"auroc": 0.0, "ap": 0.0, "f1": 0.0}
    rows = []
    for trial in range(6):
        n = 200 * 200
        # 制造"多数正常 + 少量异常 + 分数与标签相关"的合理分布
        m = rng.random(n) < 0.08
        s = rng.normal(0.0, 1.0, size=n) + m * rng.normal(0.9, 0.8, size=n)
        if trial == 0:
            s[m] -= 1.2                      # 反相关：检查不会崩
        if trial == 1:
            s = np.full(n, 0.37)             # 全同分：极端边界

        st = StreamingPixelMetrics(lo=float(s.min()) - 0.5, hi=float(s.max()) + 0.5)
        st.update(s.reshape(200, 200), m.reshape(200, 200))
        r = st.compute()

        e_au, e_ap, e_f1 = ap_auroc(s, m), ap_ap(s, m), ap_f1(s, m)[0]
        d = {
            "auroc": abs(r["pixel_auroc"] - e_au),
            "ap": abs(r["pixel_ap"] - e_ap),
            "f1": abs(r["pixel_f1"] - e_f1),
        }
        for k in worst:
            worst[k] = max(worst[k], d[k])
        rows.append((trial, e_au, r["pixel_auroc"], e_ap, r["pixel_ap"],
                     e_f1, r["pixel_f1"], max(d.values())))

    print("trial   精确AUROC  流式AUROC   精确AP   流式AP    精确F1  流式F1   最大偏差")
    for t, a1, a2, p1, p2, f1a, f1b, dm in rows:
        print(f"  {t}     {a1:.4f}     {a2:.4f}    {p1:.4f}   {p2:.4f}   "
              f"{f1a:.4f}  {f1b:.4f}   {dm:.5f}")
    ok = worst["auroc"] < 0.002 and worst["ap"] < 0.005 and worst["f1"] < 0.01
    print(f"\n最大偏差： AUROC {worst['auroc']:.5f} | AP {worst['ap']:.5f} | F1 {worst['f1']:.5f}")
    print("结论：" + ("流式实现与精确实现一致 ✅" if ok else "偏差超阈值 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    sys.exit(_selfcheck())
