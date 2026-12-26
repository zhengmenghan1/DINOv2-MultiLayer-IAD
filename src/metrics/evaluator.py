"""汇总逐类指标、总体平均及本地参考综合分。

local_composite 按像素 F1/AP、图像 F1/AP 和 AUPRO 的权重 26、18、6
计算近似分数，仅供本地比较，不等同于平台得分。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .image_metrics import image_metrics, score_from_map
from .pixel_metrics import pixel_metrics_dataset

# 赛题权重（用于本地近似综合分）
W_PIXEL = 26.0
W_IMAGE = 18.0
W_AUPRO = 6.0


@dataclass
class ClassPrediction:
    """单个类别的预测结果（分数图必须已是原图尺寸）。"""

    category: str
    score_maps: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    labels: list[bool] = field(default_factory=list)
    image_scores: list[float] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)

    def add(self, path: str, score_map: np.ndarray, mask: np.ndarray | None, is_anomalous: bool) -> None:
        sm = np.asarray(score_map, dtype=np.float64)
        self.paths.append(path)
        self.image_scores.append(score_from_map(sm))
        self.labels.append(bool(is_anomalous))
        if is_anomalous:
            if mask is None:
                raise ValueError(f"异常图缺少 mask：{path}")
            mk = np.asarray(mask).astype(bool)
            if mk.shape != sm.shape:
                raise ValueError(
                    f"分数图与 mask 尺寸不一致（{sm.shape} vs {mk.shape}）→ "
                    f"违反原图尺寸计算规则：{path}"
                )
            self.score_maps.append(sm)
            self.masks.append(mk)


def evaluate(preds: dict[str, ClassPrediction], aupru_max_fpr: float = 0.3) -> dict:
    """逐类评测 + 总体平均。"""
    per_class = {}
    for cat, p in sorted(preds.items()):
        rec: dict = {"category": cat, "n_images": len(p.labels)}
        if p.score_maps:
            praw = pixel_metrics_dataset(p.score_maps, p.masks, max_fpr=aupru_max_fpr)
            rec.update(
                {
                    "pixel_auroc": praw["pixel_auroc"],
                    "pixel_ap": praw["pixel_ap"],
                    "pixel_f1": praw["pixel_f1"],
                    "pixel_aupru": praw["pixel_aupru"],
                }
            )
        if p.image_scores:
            irec = image_metrics(np.array(p.image_scores), np.array(p.labels))
            rec.update(
                {
                    "image_auroc": irec["image_auroc"],
                    "image_ap": irec["image_ap"],
                    "image_f1": irec["image_f1"],
                }
            )
        per_class[cat] = rec

    # 总体：各类等权平均（与平台"30 类任务求平均"的口径一致）
    keys = [
        "pixel_auroc", "pixel_ap", "pixel_f1", "pixel_aupru",
        "image_auroc", "image_ap", "image_f1",
    ]
    overall = {}
    for k in keys:
        vals = [v[k] for v in per_class.values() if k in v and not np.isnan(v[k])]
        overall[k] = float(np.mean(vals)) if vals else float("nan")

    overall["local_composite"] = _composite(overall)
    return {"per_class": per_class, "overall": overall}


def _composite(m: dict) -> float:
    """按指标权重计算本地参考综合分，范围为 0–50。
    
    该值用于本地比较，不等同于平台得分。
    """
    pix = np.nanmean([m.get("pixel_f1", np.nan), m.get("pixel_ap", np.nan)])
    img = np.nanmean([m.get("image_f1", np.nan), m.get("image_ap", np.nan)])
    aur = m.get("pixel_aupru", np.nan)
    if np.isnan(pix) or np.isnan(img):
        return float("nan")
    aur = 0.0 if np.isnan(aur) else aur
    wsum = W_PIXEL + W_IMAGE + W_AUPRO
    return float((W_PIXEL * pix + W_IMAGE * img + W_AUPRO * aur) / wsum * 50.0)


# --------------------------------------------------------------------------
def save_report(result: dict, out_dir: str | Path, tag: str = "eval") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"{tag}_report.json"
    mp = out_dir / f"{tag}_report.md"
    jp.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    o = result["overall"]
    lines = [
        f"# 评测报告（{tag}）",
        "",
        "## 总体（30 类等权平均）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 像素 AUROC | {o.get('pixel_auroc', float('nan')):.4f} |",
        f"| 像素 AP | {o.get('pixel_ap', float('nan')):.4f} |",
        f"| 像素 F1 | {o.get('pixel_f1', float('nan')):.4f} |",
        f"| 像素 AUPRO | {o.get('pixel_aupru', float('nan')):.4f} |",
        f"| 图像 AUROC | {o.get('image_auroc', float('nan')):.4f} |",
        f"| 图像 AP | {o.get('image_ap', float('nan')):.4f} |",
        f"| 图像 F1 | {o.get('image_f1', float('nan')):.4f} |",
        f"| 本地近似综合分 | {o.get('local_composite', float('nan')):.2f} / 50 |",
        "",
        "> 综合分为本地近似值，平台真实公式未公开，仅用于方法横向比较。",
        "",
        "## 分类明细",
        "",
        "| 类别 | 图数 | 像素AUROC | 像素AP | 像素F1 | AUPRO | 图像AUROC | 图像AP | 图像F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cat, r in result["per_class"].items():
        def g(k):
            v = r.get(k, float("nan"))
            return f"{v:.4f}" if not (isinstance(v, float) and np.isnan(v)) else "-"

        lines.append(
            f"| {cat} | {r.get('n_images', 0)} | {g('pixel_auroc')} | {g('pixel_ap')} | "
            f"{g('pixel_f1')} | {g('pixel_aupru')} | {g('image_auroc')} | {g('image_ap')} | {g('image_f1')} |"
        )
    mp.write_text("\n".join(lines), encoding="utf-8")
    return mp, jp


def tune_thresholds(preds: dict[str, ClassPrediction], out_path: str | Path) -> dict:
    """在 dev 集上逐类调阈值（合规：只用 dev，不更新模型）。

    产物：configs/per_class.yaml —— 各类独立的图像级/像素级判定阈值。
    """
    import yaml  # 延迟导入

    cfg: dict = {"thresholds": {}}
    for cat, p in sorted(preds.items()):
        entry: dict = {}
        if p.image_scores:
            from .pixel_metrics import best_f1

            f1, th = best_f1(np.array(p.image_scores), np.array(p.labels))
            entry["image_threshold"] = float(th)
            entry["image_f1_dev"] = float(f1)
        if p.score_maps:
            from .pixel_metrics import best_f1 as bf1

            s = np.concatenate([m.ravel() for m in p.score_maps])
            m = np.concatenate([k.ravel() for k in p.masks])
            f1, th = bf1(s, m)
            entry["pixel_threshold"] = float(th)
            entry["pixel_f1_dev"] = float(f1)
        cfg["thresholds"][cat] = entry

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "# 由 tools 在 dev 集上调出（合规：dev 不进入训练）\n" + yaml.safe_dump(cfg, allow_unicode=True),
        encoding="utf-8",
    )
    return cfg
