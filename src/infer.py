"""本地推理与评测入口。

使用 frozen_inference 保持模型处于 eval/no_grad 状态，并校验参数和缓冲区
未被修改。训练记忆库仅用于查询；启用 --eval 时读取掩码并交给评测器。

用法：
    python src/infer.py --model-dir outputs/featbank/resnet50_256 --split dev --eval
    python src/infer.py --model-dir outputs/featbank/resnet50_256 --split test --out-json outputs/preds
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compliance import (  # noqa: E402
    assert_image_only_paths,
    assert_no_anomaly_info,
    frozen_inference,
    seed_everything,
)
from src.datasets.omni_ad import build_category_index, list_categories  # noqa: E402
from src.metrics import ClassPrediction, evaluate, save_report  # noqa: E402
from src.models.featbank.model import FeatBankConfig, FeatBankModel, MemoryBank  # noqa: E402


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_input_tensor(img, size: int, device: str):
    """PIL 图 → 网络输入张量，并返回原图尺寸。"""
    import torch
    from PIL import Image
    import torchvision.transforms.functional as TF

    original_hw = (img.height, img.width)  # (H, W) —— 像素级指标必须用这个尺寸
    resized = img.resize((size, size), Image.BICUBIC) if (img.width, img.height) != (size, size) else img
    t = TF.to_tensor(resized).unsqueeze(0)
    return t, original_hw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--model-dir", required=True, help="训练产物目录（含 bank 文件）")
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="dev=含标注, test=无标注")
    ap.add_argument("--categories", default="all", help="all 或逗号分隔的类别名")
    ap.add_argument("--eval", action="store_true", help="与 GT 比较算指标（仅 dev 可用）")
    ap.add_argument("--out-json", default=None, help="按平台规范导出每图结果 json")
    ap.add_argument("--save-scores", action="store_true", help="保存分数图 .npy 供可视化/调阈值")
    ap.add_argument("--limit", type=int, default=0, help="每类最多处理多少张（调试用）")
    args = ap.parse_args()

    cfg = load_cfg(Path(args.config))
    seed_everything(cfg["project"]["seed"])
    data_root = Path(cfg["paths"]["data_root"])
    model_dir = Path(args.model_dir)
    out_root = Path(cfg["paths"]["outputs"]) / "infer" / model_dir.name
    out_root.mkdir(parents=True, exist_ok=True)

    if args.eval and args.split != "dev":
        print("❌ --eval 只能用于 dev（test 集没有标注，用标注就是违规）")
        return 2

    cats = list_categories(data_root) if args.categories == "all" else args.categories.split(",")
    input_size = int(cfg["data"]["input_size"])

    fcfg = FeatBankConfig(
        backbone=cfg.get("model", {}).get("backbone", "resnet50"),
        layers=tuple(cfg.get("model", {}).get("layers", ("layer2", "layer3"))),
        input_size=input_size,
        coreset_ratio=cfg.get("model", {}).get("coreset_ratio", 0.1),
        gaussian_sigma=cfg.get("model", {}).get("gaussian_sigma", 4.0),
    )
    model = FeatBankModel(fcfg, device=cfg["project"]["device"])
    # 加载全部 bank（只读）
    for cat in cats:
        bp = model_dir / f"{cat}.pt"
        if bp.is_file():
            model.banks[cat] = MemoryBank.load(bp)
    if not model.banks:
        print(f"❌ {model_dir} 下没有找到任何 bank 文件（* .pt）")
        return 2
    missing = [c for c in cats if c not in model.banks]
    if missing:
        print(f"⚠️ 以下类别缺少 bank，将跳过：{missing}")

    preds: dict[str, ClassPrediction] = {}
    timings: list[float] = []

    from PIL import Image

    for cat in cats:
        if cat not in model.banks:
            continue
        idx = build_category_index(data_root, cat)

        if args.split == "dev":
            samples = idx.test
        else:
            samples = idx.test  # 本地只有 dev 可跑；平台测试集由适配层喂入

        if args.limit:
            samples = samples[: args.limit]

        pred = ClassPrediction(category=cat)
        cat_dir = out_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)

        for s in samples:
            with Image.open(s.image_path) as im:
                img = im.convert("RGB")

            t0 = time.perf_counter()
            tensor, original_hw = to_input_tensor(img, input_size, cfg["project"]["device"])

            # 合规核心：冻结推理 + 状态校验
            with frozen_inference(model.extractor.body):
                score_map = model.predict(tensor, cat, original_hw)

            dt = (time.perf_counter() - t0) * 1000.0
            timings.append(dt)

            if args.save_scores:
                np.save(cat_dir / f"{s.image_path.stem}.npy", score_map.astype(np.float16))

            if args.out_json:
                _write_platform_json(Path(args.out_json), s.image_path.stem, score_map, cfg)

            if args.eval:
                # 只有异常图需要 mask；正常图 mask 视为全 0（由评测器处理）
                mask = None
                if s.is_anomalous and s.mask_path:
                    mask = np.array(Image.open(s.mask_path).convert("L")) > 127
                elif not s.is_anomalous:
                    mask = np.zeros(score_map.shape, dtype=bool)
                pred.add(str(s.image_path), score_map, mask, s.is_anomalous)

        preds[cat] = pred
        print(f"  [{cat}] 处理 {len(pred.labels)} 张")

    # ---- 性能统计（单图预算 100ms）----
    if timings:
        arr = np.array(timings)
        stat = {
            "n": len(arr),
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()),
        }
        print("\n推理耗时（注意：本机 8GB 卡 ≠ 平台 4090，仅供趋势参考）")
        print(f"  平均 {stat['mean_ms']:.1f}ms | P50 {stat['p50_ms']:.1f}ms | "
              f"P95 {stat['p95_ms']:.1f}ms | 最大 {stat['max_ms']:.1f}ms")
        if stat["p95_ms"] > 100:
            print("  [warn] P95 超过 100ms，平台性能需另行实测")
        (out_root / "timing.json").write_text(json.dumps(stat, indent=2), encoding="utf-8")

    # ---- 评测 ----
    if args.eval and preds:
        result = evaluate(preds)
        mp, jp = save_report(result, ROOT / "outputs" / "reports", tag=f"{model_dir.name}_{args.split}")
        o = result["overall"]
        print("\n=== 总体指标（30 类等权平均）===")
        print(f"  像素 AUROC {o['pixel_auroc']:.4f} | 像素 AP {o['pixel_ap']:.4f} | "
              f"像素 F1 {o['pixel_f1']:.4f} | AUPRO {o['pixel_aupru']:.4f}")
        print(f"  图像 AUROC {o['image_auroc']:.4f} | 图像 AP {o['image_ap']:.4f} | "
              f"图像 F1 {o['image_f1']:.4f}")
        print(f"  本地近似综合分 {o['local_composite']:.2f} / 50")
        print(f"\n报告：{mp}")

    return 0


def _write_platform_json(out_dir: Path, stem: str, score_map: np.ndarray, cfg: dict) -> None:
    """导出平台结果 JSON；无缺陷图像也写入文件，内容为 []。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    th = float(cfg.get("infer", {}).get("pixel_threshold", 0.5))

    payload: list[dict] = []
    if float(score_map.max()) >= th:
        # 简化：用包围盒近似；正式版应输出 polygon
        ys, xs = np.where(score_map >= th)
        if ys.size:
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            payload.append(
                {
                    "category_Name": "1",
                    "score": float(round(float(score_map.max()), 6)),
                    "id": 1,
                    "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]],
                    "type": "polygon",
                }
            )

    (out_dir / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
