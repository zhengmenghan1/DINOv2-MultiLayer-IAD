"""用直方图增量估计 AUPRO。

对每个阈值，PRO 为各缺陷连通域覆盖率的平均值；
在指定 FPR 区间内对 PRO 曲线积分并归一化，默认上限为 0.3。
累积时保存正常像素直方图和各连通域直方图，避免保存全部图像。
结果受分箱数量、分数范围及连通域数量上限影响。
"""

from __future__ import annotations

import numpy as np

# numpy 2.x 把 trapz 改名为 trapezoid；镜像内是 numpy 1.26（只有 trapz）
trapz = getattr(np, "trapezoid", None) or np.trapz


class StreamingAUPRO:
    """增量累积 AUPRO。

    用法::

        pro = StreamingAUPRO(lo=-3.0, hi=6.0)
        for score_map, mask in stream:   # mask=None 表示整图正常
            pro.update(score_map, mask)
        r = pro.compute()                # -> {"aupro", "pro_limit", "fpr_limit", ...}
    """

    def __init__(self, lo: float = -3.0, hi: float = 6.0,
                 n_bins: int = 512, limit: float = 0.3,
                 max_regions_per_image: int = 400):
        if hi <= lo:
            raise ValueError("hi 必须大于 lo")
        self.lo = float(lo)
        self.hi = float(hi)
        self.n_bins = int(n_bins)
        self.limit = float(limit)
        self.max_regions = int(max_regions_per_image)

        self.neg = np.zeros(self.n_bins, dtype=np.int64)   # 全部正常像素
        self.total_neg = 0
        # 每个坏块一行直方图（uint32 足够：单块像素数不会溢出）
        self.region_hists: list[np.ndarray] = []
        self.n_images = 0
        self.n_anom_images = 0
        self.skipped_regions = 0

    # ------------------------------------------------------------------ #
    def _idx(self, s: np.ndarray) -> np.ndarray:
        i = (s - self.lo) * (self.n_bins / (self.hi - self.lo))
        return np.clip(i.astype(np.int64), 0, self.n_bins - 1)

    def update(self, score_map: np.ndarray, mask: np.ndarray | None) -> None:
        """累积一张图。mask=None 表示整图正常（只贡献 FPR）。"""
        s = np.asarray(score_map, dtype=np.float64).ravel()
        idx = self._idx(s)

        if mask is None:
            self.neg += np.bincount(idx, minlength=self.n_bins)
            self.total_neg += s.size
            self.n_images += 1
            return

        m = np.asarray(mask).astype(bool).ravel()
        if m.shape != s.shape:
            raise ValueError(
                f"分数图与 mask 尺寸不一致（{s.shape} vs {m.shape}）→ 违反原图尺寸规则")

        # 正常像素（含异常图上的非缺陷区）都进 FPR
        neg_idx = idx[~m]
        self.neg += np.bincount(neg_idx, minlength=self.n_bins)
        self.total_neg += s.size

        # 逐连通域：只对每个坏块内部的分数做直方图
        import cv2
        m2d = np.asarray(mask).astype(bool).astype(np.uint8)
        ncc, lab = cv2.connectedComponents(m2d, connectivity=8)
        if ncc <= 1:
            self.n_images += 1
            self.n_anom_images += 1
            return
        areas = np.bincount(lab.ravel(), minlength=ncc)[1:]     # 去掉背景
        order = np.argsort(-areas)[: self.max_regions] + 1      # 取面积最大的前 K 块
        self.skipped_regions += max(0, (ncc - 1) - len(order))

        for rid in order:
            sel = (lab.ravel() == rid)
            if not sel.any():
                continue
            h = np.bincount(idx[sel], minlength=self.n_bins).astype(np.int64)
            self.region_hists.append(h)
        self.n_images += 1
        self.n_anom_images += 1

    # ------------------------------------------------------------------ #
    def compute(self) -> dict:
        if self.total_neg == 0 or not self.region_hists:
            return {"aupro": float("nan"), "n_regions": 0,
                    "n_images": self.n_images, "n_anom_images": self.n_anom_images}

        R = np.stack(self.region_hists)                      # (n_regions, bins)
        sizes = R.sum(axis=1)                                # 每块像素数
        cum = np.cumsum(R[:, ::-1], axis=1)[:, ::-1]         # cum[i] = Σ_{j>=i}
        overlap = cum / sizes[:, None]                       # 每块的 overlap 曲线
        pro = overlap.mean(axis=0)                           # PRO(i)

        fpr = np.cumsum(self.neg[::-1])[::-1] / self.total_neg   # FPR(i)，随 i 递减
        # 阈值从高到低 = i 从大到小 = fpr 从 0 往上涨。把曲线按 fpr 升序排好。
        order = np.argsort(fpr)
        fpr_s, pro_s = fpr[order], pro[order]

        lim = self.limit
        keep = fpr_s <= lim
        if not keep.any():
            # 连最低阈值都超限：给一个保守的 0
            return {"aupro": 0.0, "n_regions": len(self.region_hists),
                    "fpr_limit": float("nan"), "pro_limit": float("nan"),
                    "n_images": self.n_images,
                    "n_anom_images": self.n_anom_images,
                    "skipped_regions": self.skipped_regions}
        fpr_k = np.concatenate([[0.0], fpr_s[keep]])
        pro_k = np.concatenate([[pro_s[keep][0]], pro_s[keep]])
        # 尾部补到恰好 = limit，避免积分因采样稀疏而偏小
        if fpr_k[-1] < lim:
            fpr_k = np.concatenate([fpr_k, [lim]])
            pro_k = np.concatenate([pro_k, [pro_s[keep][-1]]])
        aupro = float(trapz(pro_k, fpr_k) / lim)
        return {"aupro": aupro,
                "n_regions": len(self.region_hists),
                "fpr_limit": float(fpr_s[keep][-1]),
                "pro_limit": float(pro_s[keep][-1]),
                "n_images": self.n_images,
                "n_anom_images": self.n_anom_images,
                "skipped_regions": self.skipped_regions}


# ---------------------------------------------------------------------- #
def _selfcheck() -> int:
    """构造一个"理论值已知"的例子验证。"""
    import cv2

    rng = np.random.default_rng(3)
    H = W = 240
    mask = np.zeros((H, W), bool)
    mask[40:80, 40:80] = True       # 块1：1600 px
    mask[150:170, 150:210] = True   # 块2：1200 px

    # 构造分数：块内分数 ~ N(2,0.5)，其余 ~ N(0,0.5)
    s = rng.normal(0.0, 0.5, (H, W))
    s[mask] = rng.normal(2.0, 0.5, int(mask.sum()))

    # 理论：阈值 t 时，块内检出率 = P(N(2,0.5) >= t)，FPR = P(N(0,0.5) >= t)
    from scipy.stats import norm
    lo, hi, nb = -1.0, 4.0, 512
    pro = StreamingAUPRO(lo=lo, hi=hi, n_bins=nb, limit=0.3)
    pro.update(s, mask)
    # 加一张正常图
    pro.update(rng.normal(0.0, 0.5, (H, W)), None)
    r = pro.compute()

    ts = lo + np.arange(nb) * (hi - lo) / nb
    fpr_t = 1 - norm.cdf(ts, 0.0, 0.5)
    ov1 = 1 - norm.cdf(ts, 2.0, 0.5)
    pro_t = ov1                                 # 两块同分布 → overlap 相同
    keep = fpr_t <= 0.3
    # fpr_t 随 ts 递增而递减 → 必须翻成升序再积分，否则符号反
    o2 = np.argsort(fpr_t[keep])
    aupro_theory = trapz(pro_t[keep][o2], fpr_t[keep][o2]) / 0.3
    print(f"直方图版 AUPRO = {r['aupro']:.4f}")
    print(f"理论值          = {aupro_theory:.4f}")
    print(f"偏差            = {abs(r['aupro'] - aupro_theory):.4f}")
    ok = abs(r["aupro"] - aupro_theory) < 0.02
    print("结论：" + ("一致 ✅" if ok else "偏差过大 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selfcheck())
