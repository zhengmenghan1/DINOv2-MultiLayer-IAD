#!/usr/bin/env python3
"""平台推理入口。

读取 param.json、图像和训练记忆库，使用冻结主干提取 patch 特征，
计算最近邻距离，按逐类配置生成多边形、连续分数图和图像级分数。
输出包括 /output/<图片名>.json、reasoning.log，以及 /input/pred/ 下
的 npy 分数图和 pred.json。无缺陷图片的结果 JSON 为 []。

本地调用：
    python tools/run_inference.py --input-dir dev_images --output-dir /tmp/out
平台调用：
    python tools/run_inference.py --param /input/param.json --output-dir /output

环境变量：
    OMNIAD_PIPE=0       关闭完整流水线，保留单线程解码预取
    OMNIAD_PREFETCH=0   关闭完整流水线，保留单线程解码预取
    OMNIAD_WORKERS=4    解码和缩放线程数，范围 1~4
    OMNIAD_WRITERS=1    产物写入线程数，范围 1~4
    OMNIAD_NPY512=0     使用原图尺寸分数图，默认输出长边 512
    OMNIAD_FORCE_FP32=1 使用 fp32 主干
    OMNIAD_FORCE_CPU=1  使用 CPU

推理不读取标注，不更新主干参数或训练记忆库。
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from src.compliance import assert_readonly_bank  # noqa: E402
from src.image_io import imread_rgb  # noqa: E402
from src.models.featbank.normalstats import NormalStats  # noqa: E402
from src.models.featbank.pixel_fusion import blend_pixel_maps  # noqa: E402
from src.platform.result_json import PredWriter, ReasoningLog, write_result_json  # noqa: E402
from src.postprocess import score_map_to_polygons  # noqa: E402

CLASS_NAMES = [
    "air_conditioner_filter", "battery_piece", "battery_tab2", "button1",
    "capacitor1", "capacitor3", "ceramic_wafer", "character_string", "chip1",
    "cloth3", "coffee_cup_lid1", "dumplings2", "ice_cream_stick",
    "infusion_bottle_bottom5", "infusion_pipe_interface2", "iron_lattice", "led",
    "lunch_box_lid", "nameplate7", "remote_control", "resistance13",
    "screw_thread", "silicon_piece1", "solar_panel", "spindle_top", "wafer2",
    "webbing", "work_piece12", "work_piece14", "work_piece7",
]


def guess_class_from_param(param: dict, input_dir=None) -> str | None:
    """从 param.json / 输入目录路径里找类别名。找不到返回 None。

    查找顺序（2026-09-13 加固：平台若不往 param 里带类名，原先会直接拒绝运行
    → 整个任务零输出；补两条便宜线索）：
      1. param.json 全文（含 modelPath/cnnParam 等）
      2. 输入目录路径（类名常出现在挂载层级里，如 /imgs/coffee_cup_lid1/）
    """
    blob = json.dumps(param, ensure_ascii=False).lower()
    hits = [c for c in CLASS_NAMES if c.lower() in blob]
    if len(hits) == 1:
        return hits[0]
    # 退一步：按路径片段匹配（有些平台把类名放在目录层级里）
    for key in ("modelPath", "imagePath"):
        v = str(param.get(key, ""))
        for c in CLASS_NAMES:
            if c in v:
                return c
    if input_dir is not None:
        s = str(input_dir)
        for c in CLASS_NAMES:
            if c in s:
                return c
    return None


def class_from_path(p: Path, input_dir: Path) -> str | None:
    """从图像相对路径识别类名，优先采用最长匹配。"""
    try:
        rel = str(p.relative_to(input_dir))
    except ValueError:
        rel = str(p)
    hits = sorted((c for c in CLASS_NAMES if c in rel), key=len, reverse=True)
    return hits[0] if hits else None


def load_size_map() -> dict:
    """读取 configs/size_to_class.json 中的图像尺寸与类名映射。
    
    当参数和路径无法确定类名时，使用尺寸唯一的类别作为候选。
    """
    p = ROOT / "configs" / "size_to_class.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def image_hw(p: Path) -> tuple[int, int] | None:
    """只读取图片头中的原始 (H,W)，失败时返回 None。
    
    用于生成缺失结果的占位分数图，保持与输入图像尺寸一致。
    """
    try:
        from PIL import Image
        with Image.open(p) as im:
            w, h = im.size
    except Exception:                                       # noqa: BLE001
        return None
    return (int(h), int(w)) if w > 0 and h > 0 else None


def class_from_size(p: Path, smap: dict) -> str | None:
    hw = image_hw(p)
    return smap.get(f"{hw[1]}x{hw[0]}") if hw else None


def class_from_bank(banks_dir: Path, param: dict,
                    input_dir: Path | None) -> tuple[str | None, str]:
    """从唯一候选记忆库的 meta.category 读取类名。
    
    参数、路径和图像尺寸无法确定类别时使用此信息；存在多个候选记忆库时
    返回 None，避免将其他类别的记忆库用于当前图像。
    """
    pts: list[Path] = []
    src = ""
    try:
        pts = sorted(banks_dir.glob("*.pt"))
        src = str(banks_dir)
    except Exception as exc:                               # noqa: BLE001
        return None, f"扫描记忆库目录失败：{exc}"
    if not pts:
        try:
            bin_p = find_output_bin(
                param, [input_dir, input_dir.parent if input_dir else None])
            if bin_p:
                ex = load_banks_from_bin(bin_p)
                if ex:
                    pts = sorted(ex.glob("*.pt"))
                    src = str(bin_p)
        except Exception as exc:                           # noqa: BLE001
            return None, f"读 output.bin 失败：{exc}"
    if not pts:
        return None, f"没有可用记忆库（{src or banks_dir}）"
    if len(pts) > 1:
        return None, f"找到 {len(pts)} 个记忆库，无法判定唯一类"
    try:
        z = torch.load(pts[0], map_location="cpu", weights_only=False)
        cat = (z.get("meta") or {}).get("category")
    except Exception as exc:                               # noqa: BLE001
        return None, f"读 {pts[0].name} 失败：{exc}"
    if not cat:
        return None, f"{pts[0].name} 的 meta 里没有 category"
    return str(cat), f"bank meta（{src}/{pts[0].name}）"


def resolve_min_score(param: dict) -> float:
    """读取 cnnParam.MinScore；缺省或解析失败时使用 0.5。
    
    该工作点用于连续分数归一化，应与平台下发的阈值保持一致。
    """
    cp = param.get("cnnParam")
    raw = cp.get("MinScore") if isinstance(cp, dict) else None
    if raw is None:
        raw = param.get("MinScore")
    if raw is None:
        return 0.5
    try:
        v = float(raw)
    except (TypeError, ValueError):
        print(f"  [warn] cnnParam.MinScore={raw!r} 不是数字 → 用 0.5", flush=True)
        return 0.5
    if not (0.0 < v < 1.0):
        print(f"  [warn] cnnParam.MinScore={v} 不在 (0,1) → 用 0.5", flush=True)
        return 0.5
    return v


def input_candidates(raw: str) -> list[Path]:
    """按顺序生成 imagePath 的候选路径并去重。
    
    兼容相对 /input 的路径、容器内绝对路径及普通相对路径。
    """
    if not raw:
        return []
    cands = [Path(raw), Path("/input") / raw.lstrip("/")]
    if not Path(raw).is_absolute():
        cands.append(Path("/input") / raw)
        cands.append(Path.cwd() / raw)
    seen: set[str] = set()
    out: list[Path] = []
    for c in cands:
        k = str(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def resolve_input_dir(raw: str) -> Path | None:
    """把 `imagePath` 解析成真实存在的目录；都试不出来返回 None。"""
    for c in input_candidates(raw):
        if c.is_dir():
            return c
    return None


def find_output_bin(param: dict, search_dirs) -> Path | None:
    """在 param.json 字段与常见位置里找训练产物 output.bin（复现通道）。"""
    cands: list[Path] = []
    if isinstance(param, dict):
        for v in param.values():
            if isinstance(v, str) and v.lower().endswith(".bin"):
                cands.append(Path(v))
                # 规范 1.3：modelPath 是「相对 /input 的路径」，如 /model/xxx.bin
                cands.append(Path("/input") / v.lstrip("/"))
                cands.append(Path("/input") / v)
    for d in search_dirs:
        if d and Path(d).is_dir():
            cands += list(Path(d).rglob("output.bin"))
    for p in cands:
        if p.is_file():
            return p
    return None


def load_banks_from_bin(bin_path: Path,
                        dst: Path = Path("/tmp/loaded_banks")) -> Path | None:
    """output.bin（= banks 目录的 zip）→ 解到 dst；失败返回 None。"""
    try:
        with zipfile.ZipFile(bin_path) as z:
            if not any(n.endswith(".pt") for n in z.namelist()):
                return None
            dst.mkdir(parents=True, exist_ok=True)
            z.extractall(dst)
            return dst
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 设备选择（与 docker/train.py::pick_device 同源，改一处要同步另一处）
# ---------------------------------------------------------------------------
def pick_device(prefer: str | None = None, probe_timeout: int = 90) -> str:
    """在子进程中验证 CUDA 和 Conv2d，失败时返回 CPU。
    
    ViT 的 patch embedding 使用卷积；子进程探测可隔离缺库或驱动异常
    造成的进程中止。
    """
    if prefer:
        return prefer
    if os.environ.get("OMNIAD_FORCE_CPU") == "1":
        print("  [info] OMNIAD_FORCE_CPU=1 → 强制 CPU", flush=True)
        return "cpu"
    try:
        if not torch.cuda.is_available():
            print("  [info] CUDA 不可用 → CPU", flush=True)
            return "cpu"
    except Exception as exc:                                    # noqa: BLE001
        print(f"  [warn] torch.cuda.is_available() 异常（{exc}）→ CPU", flush=True)
        return "cpu"

    # 探针必须包含 Conv2d（ViT 的 patch embed 就是它）
    code = ("import torch, torch.nn.functional as F;"
            "assert torch.cuda.is_available();"
            "x=torch.zeros(8,8,device='cuda');y=(x@x).sum().item();"
            "c=F.conv2d(torch.zeros(1,3,16,16,device='cuda'),"
            "torch.zeros(4,3,3,3,device='cuda'));c.sum().item();"
            "print('CUDA_OK')")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=probe_timeout)
        if "CUDA_OK" in (r.stdout or ""):
            print("  [info] CUDA 探针（含卷积算子）通过 → 用 GPU", flush=True)
            return "cuda"
        print(f"  [warn] CUDA 探针失败 → 降级 CPU：{(r.stderr or '')[-300:]}",
              flush=True)
        return "cpu"
    except subprocess.TimeoutExpired:
        print(f"  [warn] CUDA 探针 {probe_timeout}s 未返回（疑似驱动/算力不匹配挂死）"
              f" → 降级 CPU", flush=True)
        return "cpu"
    except Exception as exc:                                    # noqa: BLE001
        print(f"  [warn] CUDA 探针异常（{exc}）→ 降级 CPU", flush=True)
        return "cpu"


# ---------------------------------------------------------------------------
# 主干缓存：同一个 (主干, 层, 尺寸, 设备) 只构建一次
# ---------------------------------------------------------------------------
_EXTRACTOR_CACHE: dict = {}


def get_extractor(backbone: str, layers, image_size: int, device: str,
                  resize_mode: str):
    """按主干、特征层、输入尺寸、设备和缩放模式缓存特征提取器。
    
    配置相同的类别复用主干，减少重复加载权重的开销。
    缓存随进程保留；显存占用取决于不同配置的数量。
    """
    key = (backbone, tuple(layers), int(image_size), str(device), str(resize_mode))
    ext = _EXTRACTOR_CACHE.get(key)
    if ext is None:
        from src.models.featbank.vit import ViTFeatureExtractor
        print(f"  [info] 构建主干 {backbone} size={image_size} "
              f"resize={resize_mode} device={device}", flush=True)
        ext = ViTFeatureExtractor(backbone, tuple(layers), int(image_size),
                                  device, resize_mode=resize_mode)
        ext.model.eval()          # 确保 BN/Dropout 处于推理状态
        _EXTRACTOR_CACHE[key] = ext
    return ext


class BankRunner:
    """一个类的完整推理器：主干 + 记忆库 + 阈值 + 后处理参数。"""

    def __init__(self, bank_path: Path, device: str, per_cfg: dict | None = None,
                 ns_path: Path | None = None):
        import timm  # noqa: F401

        z = torch.load(bank_path, map_location="cpu", weights_only=False)
        m = z["meta"]
        self.meta = m
        per_cfg = per_cfg or {}

        # 阈值必须来自逐类配置或 bank 元数据；默认零阈值会使全部非负分数被判为异常。
        pc_thr = per_cfg.get("threshold")
        m_thr = m.get("threshold")
        if pc_thr is None and m_thr is None:
            raise ValueError(
                f"{bank_path.name}: 找不到阈值 —— configs/per_class.yaml 缺少 "
                f"'{m['category']}' 条目，且 bank meta 也无 threshold。拒绝以默认值 0 运行。")
        if pc_thr is not None and m_thr is not None and abs(float(pc_thr) - float(m_thr)) > 1e-6:
            print(f"  [warn] {m['category']}: bank 内嵌阈值 {m_thr} ≠ YAML {pc_thr}，以 YAML 为准")

        # 相同主干配置复用特征提取器，避免重复加载权重。
        # half 使用特征提取器默认配置：CUDA 半精度，CPU 单精度。
        self.ext = get_extractor(m["backbone"], m["layers"], m["image_size"],
                                 device, m.get("resize_mode", "square"))
        # CUDA 使用 fp16 记忆库以减少显存和矩阵乘开销；CPU 使用 fp32。
        _b = z["bank"]
        self.bank = (_b.half() if str(device).startswith("cuda") else _b.float()
                     ).to(torch.device(device))
        if self.bank.dim() != 2:
            raise ValueError(f"bank形状异常：{tuple(self.bank.shape)}")
        self.bank.requires_grad_(False)          # 推理时保持只读

        # normalstats：训练期仅用正常图拟合 patch 位置的均值和方差。
        # 推理时结合邻近位置残差进行有界乘性门控，状态保持冻结。
        # 默认关闭；启用时保留原分数分支，并按配置权重融合。
        self.normalstats = None
        self.normalstats_pixel_blend = float(
            per_cfg.get("normalstats_pixel_blend", 0.0) or 0.0)
        if not np.isfinite(self.normalstats_pixel_blend) or not 0 <= self.normalstats_pixel_blend <= 1:
            raise ValueError("normalstats pixel blend 必须在 [0,1]")
        self.normalstats_strength = float(
            per_cfg.get("normalstats_strength", 0.0) or 0.0)
        if not 0 <= self.normalstats_strength <= .5:
            raise ValueError("normalstats strength 必须在 [0,0.5]")
        self.last_baseline_map = None
        if self.normalstats_pixel_blend > 0 and self.normalstats_strength > 0:
            self.normalstats = NormalStats(
                torch.load(ns_path, map_location=device, weights_only=True),
                torch.device(device), m, self.bank.shape[1])

        # 校验 eval 模式、参数冻结及记忆库无梯度状态（见 COMPLIANCE.md C1/C2/C3）。
        # predict 使用 inference_mode；这里避免在逐图路径计算全量 state_dict 指纹。
        _m = self.ext.model
        if _m.training or any(mod.training for mod in _m.modules()):
            raise RuntimeError("主干未处于 eval 模式 → 违反约束5（推理时必须完全冻结）")
        _trainable = [n for n, p in _m.named_parameters() if p.requires_grad]
        if _trainable:
            raise RuntimeError(
                f"主干仍有可训练参数 {_trainable[:3]} → 违反约束5（禁止任何 TTA/微调）")
        assert_readonly_bank(self.bank)
        # 优先使用 YAML 标定配置，其次使用记忆库元数据
        self.threshold = float(pc_thr if pc_thr is not None else m_thr)
        self.sigma = float(per_cfg.get("sigma", m.get("sigma", 1.0)))
        self.min_area = int(per_cfg.get("min_area", m.get("min_area", 0)))
        self.open_k = int(m.get("open_ksize", 0))
        self.close_k = int(m.get("close_ksize", 0))
        self.eps = float(m.get("approx_eps_ratio", 0.002))
        # 逐类像素后处理与图像分聚合，由 configs/per_class.yaml 配置。
        # pixel_post：写盘前对归一化图做 cs 锐化（只喂 npy，多边形/图像分不受影响）
        # image_agg 指定 pred.json 中 anomaly_score 的聚合方式，默认 max。
        pp = per_cfg.get("pixel_post") or None
        if pp:
            if "up_k" in pp:
                # 峰值保持上采样参数。
                pp = {"up_k": int(pp["up_k"]),
                      "up_blend": float(pp.get("up_blend", 0.5))}
            else:
                pp = {"cs_sigma": float(pp["cs_sigma"]),
                      "cs_lambda": float(pp["cs_lambda"])}
        self.pixel_post = pp
        self.image_agg = (str(per_cfg["image_agg"])
                          if per_cfg.get("image_agg") else None)

    @torch.inference_mode()
    def predict(self, image, orig_hw=None,
                want_polygons: bool = True, out_hw: tuple[int, int] | None = None,
                image_min_score: float = 0.5):
        """返回 (多边形列表, 分数图)，或在 want_polygons=False 时返回 (参数元组, 分数图)。

        image 支持 RGB ndarray，或已缩放的 PIL 图像；后者需另传 orig_hw=(W,H)。
        预处理在尺寸一致时跳过 resize，供解码预取线程复用。

        out_hw 指定分数图输出尺寸，省略时输出原图尺寸。使用长边 512 的目标尺寸时，
        形态学参数按比例缩放，多边形坐标再映射回原图。
        参数元组为 (thr, min_area, open_k, close_k, eps, sx, sy, grid_score)，
        最后一项是由 patch 网格计算的图像级分数，原图尺寸分支中为 None。
        写线程读取分数图时不修改原数组。
        """
        from PIL import Image

        from src.models.featbank.vit import nn_distance

        if isinstance(image, np.ndarray):
            pil = Image.fromarray(image)
            W, H = pil.size
        else:
            pil, (W, H) = image, orig_hw
        x = self.ext.preprocess(pil).unsqueeze(0)
        feats, (h, w) = self.ext.features(x)

        # 查询特征在 fp32 中归一化；nn_distance 按 bank.dtype 执行矩阵乘。
        # 与 PatchBank.score_map 共用距离计算逻辑。
        q = feats[0].float()
        q = q / (q.norm(dim=1, keepdim=True) + 1e-8)
        q = q.to(self.bank.device)
        g = nn_distance(q, self.bank).float().cpu().numpy().reshape(h, w)
        g = gaussian_filter(g, sigma=self.sigma)
        # normalstats 的有界乘性门控；保留 base_g 供后续融合。
        # normalstats_pixel_blend=0 时使用原分支分数图。
        if self.normalstats is not None:
            base_g = g
            # distances 要在 normalstats 所在的设备上（它是 GPU 张量），
            # 门控结果转回 CPU 后参与 numpy 后处理。
            _dev = self.normalstats.mean.device
            adjusted = self.normalstats.adjust(
                q, torch.from_numpy(g.reshape(-1)).to(_dev), (h, w),
                self.normalstats_strength)
            g = gaussian_filter(adjusted.float().cpu().numpy().reshape(h, w),
                                sigma=self.sigma)

        if out_hw is not None:
            # 直接插值到调用方指定的评测目标尺寸。
            up = F.interpolate(torch.from_numpy(g)[None, None],
                               size=(int(out_hw[0]), int(out_hw[1])),
                               mode="bilinear", align_corners=False)[0, 0].numpy()
            # 按配置权重融合原分支与 normalstats 分支。
            if self.normalstats is not None:
                base_up = F.interpolate(
                    torch.from_numpy(base_g)[None, None],
                    size=(int(out_hw[0]), int(out_hw[1])),
                    mode="bilinear", align_corners=False)[0, 0].numpy()
                w_ns = float(self.normalstats_pixel_blend)
                up = blend_pixel_maps(base_up, up, w_ns)
                # 图像级分数仍由未融合的 patch 网格计算。
                g = base_g
            s = max(H, W) / 512.0
            ma = int(round(self.min_area / (s * s))) if self.min_area else 0
            ok = max(1, int(round(self.open_k / s))) if self.open_k else 0
            ck = max(1, int(round(self.close_k / s))) if self.close_k else 0
            # 图像级分数取自 patch 网格，避免输出分辨率改变最大值的采样结果。
            # 归一化公式与 PredWriter.normalize 一致。
            _thr = self.threshold if (self.threshold and self.threshold > 0) else 1.0
            _ms = float(image_min_score) if (image_min_score and image_min_score > 0) else 0.5
            grid_score = min(1.0, max(0.0, float(g.max()) * _ms / _thr))
            cfg = (self.threshold, ma, ok, ck, self.eps,
                   W / out_hw[1], H / out_hw[0], grid_score)
            if not want_polygons:
                return cfg, up
            polys = score_map_to_polygons(
                up, threshold=self.threshold, min_area=ma,
                open_ksize=ok, close_ksize=ck, approx_eps_ratio=self.eps)
            sx, sy = W / out_hw[1], H / out_hw[0]
            if (sx, sy) != (1.0, 1.0):
                polys = [[c * sx if i % 2 == 0 else c * sy
                          for i, c in enumerate(seg)] for seg in polys]
            return polys, up
        # 未指定 out_hw 时，分数图插值回原图尺寸。
        up = F.interpolate(torch.from_numpy(g)[None, None], size=(H, W),
                           mode="bilinear", align_corners=False)[0, 0].numpy()
        cfg = (self.threshold, self.min_area, self.open_k,
               self.close_k, self.eps, 1.0, 1.0, None)
        if not want_polygons:
            return cfg, up
        polys = score_map_to_polygons(
            up, threshold=self.threshold, min_area=self.min_area,
            open_ksize=self.open_k, close_ksize=self.close_k,
            approx_eps_ratio=self.eps)
        return polys, up


def iter_images(input_dir: Path):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    # 平台可能把图平铺也可能带子目录 → 递归扫描，按相对路径排序保证顺序稳定
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


class ErrorReport:
    """将调用方上报的异常追加到 <out_dir>/error_report.txt。

    报告独立于平台推理日志，便于任务结束后检查输出失败等问题。
    写报告失败时跳过，避免错误记录再次中断推理。
    """

    _HINTS = {
        errno.ENOSPC: "⚠️ 磁盘已满（ENOSPC）—— 产物必然不全，先清盘再重跑",
        errno.EACCES: "⚠️ 权限被拒（EACCES）—— 检查目录/文件权限",
        errno.EROFS: "⚠️ 文件系统只读（EROFS）—— 检查挂载",
    }

    def __init__(self, out_dir: Path):
        self.path = Path(out_dir) / "error_report.txt"
        self.n_errors = 0
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(f"error_report.txt  任务开始 {time.strftime('%F %T')}\n"
                        f"（本文件只记录异常；无异常则只有这一行）\n")
        except Exception:                                    # noqa: BLE001
            pass

    def write(self, msg: str, exc: BaseException | None = None) -> None:
        self.n_errors += 1
        hint = ""
        if isinstance(exc, OSError) and getattr(exc, "errno", None) in self._HINTS:
            hint = f"\n    {self._HINTS[exc.errno]}"
        tb = ""
        if exc is not None:
            tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"\n[#{self.n_errors}] {time.strftime('%F %T')}  {msg}"
                        f"{hint}\n" + (f"    {tb}\n" if tb else ""))
        except Exception:                                    # noqa: BLE001
            pass
        print(f"  [error] {msg}", flush=True)

    def summary(self) -> str:
        if self.n_errors == 0:
            return ""
        return (f"⚠️ 本次任务共 {self.n_errors} 个错误，已留痕：{self.path}"
                f"（平台侧可从产物目录直接下载查看）")


def _log_machine_env(device: str) -> None:
    """记录 CPU、内存、GPU 和软件版本，供环境排查与性能分析。

    信息来自系统接口；不可用的项目跳过，探测失败不影响推理。
    """
    try:
        print("  [env] ===== 机器环境 =====", flush=True)
        cpu_model = ""
        try:                                    # Linux（平台容器）
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except Exception:                       # noqa: BLE001
            pass
        try:
            import os as _os
            n_logical = _os.cpu_count() or 0
            try:
                n_avail = len(_os.sched_getaffinity(0))
            except Exception:                   # noqa: BLE001
                n_avail = n_logical
            print(f"  [env] CPU: {cpu_model or '未知'} | 逻辑核 {n_logical}"
                  f" | 可用核 {n_avail}", flush=True)
        except Exception:                       # noqa: BLE001
            print("  [env] CPU: 探测失败", flush=True)
        try:                                    # 内存总量（Linux）
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        kb = int(line.split()[1])
                        print(f"  [env] 内存: {kb / 1024 / 1024:.1f} GB",
                              flush=True)
                        break
        except Exception:                       # noqa: BLE001
            pass
        try:
            import torch as _t
            if device == "cuda" and _t.cuda.is_available():
                p = _t.cuda.get_device_properties(0)
                total_gb = p.total_memory / 1024 ** 3
                print(f"  [env] GPU: {p.name} | 显存 {total_gb:.1f} GB"
                      f" | torch {_t.__version__}", flush=True)
            else:
                print(f"  [env] GPU: 无（device={device}）", flush=True)
        except Exception:                       # noqa: BLE001
            pass
        print(f"  [env] 线程配置: OMNIAD_WORKERS={os.environ.get('OMNIAD_WORKERS', '(默认4)')}"
              f" OMNIAD_PIPE={os.environ.get('OMNIAD_PIPE', '(默认1)')}"
              f" OMNIAD_PREFETCH={os.environ.get('OMNIAD_PREFETCH', '(默认1)')}",
              flush=True)
        print("  [env] ====================", flush=True)
    except Exception:                           # noqa: BLE001
        pass                                    # 环境信息采集失败时继续主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="", help="平台 /input/param.json")
    ap.add_argument("--input-dir", default="", help="本地模拟：图片目录")
    ap.add_argument("--output-dir", default=str(ROOT / "outputs" / "preds"))
    ap.add_argument("--banks", default=str(ROOT / "docker" / "models" / "banks"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "per_class.yaml"),
                    help="逐类配置（尺寸/主干/阈值）——阈值的**权威来源**")
    ap.add_argument("--default-class", default="")
    ap.add_argument("--class-name", default="", help="强制指定类（调试用）")
    ap.add_argument("--pred-dir", default="",
                    help="npy 指标产物目录（规范 1.4.1）。默认 <input-dir>/pred")
    ap.add_argument("--no-pred", action="store_true",
                    help="关闭 npy 产物写入（调试/快速跑用）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    args.device = pick_device(args.device)
    _log_machine_env(args.device)          # 记录运行环境
    out_dir = Path(args.output_dir)
    banks_dir = Path(args.banks)
    out_dir.mkdir(parents=True, exist_ok=True)
    err_rep = ErrorReport(out_dir)         # 独立错误报告
    # npy 指标产物目录：平台把输入挂到 /input，规范要求 /input/pred/
    _pred_dir = Path(args.pred_dir) if args.pred_dir else None

    # ---- 解析输入 ----
    param, input_dir, cls = {}, None, None
    raw_ip = ""
    if args.param:
        pt = Path(args.param)
        if pt.exists():
            # utf-8-sig：容忍 BOM（Windows 侧工具生成的 param.json 可能带 BOM，
            # 带 BOM 的首键可能无法与 imagePath 匹配）
            param = json.loads(pt.read_text(encoding="utf-8-sig"))
        raw_ip = param.get("imagePath") or param.get("imageDir") or ""
        # 规范 1.3：imagePath 是「相对 /input 的路径」（示例 /imgs）→ 先试原值再补 /input
        input_dir = resolve_input_dir(raw_ip)
        if input_dir is None:
            input_dir = Path(raw_ip) if raw_ip else pt.parent
        cls = guess_class_from_param(param, input_dir)
    elif args.input_dir:
        input_dir = Path(args.input_dir)
        cls = guess_class_from_param({}, input_dir)
    else:
        raise SystemExit("必须给 --param 或 --input-dir")
    if args.class_name:
        cls = args.class_name
    if cls is None:
        cfg = {}
        if Path(args.config).exists():
            cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if cfg.get("default_class"):
            cls = cfg["default_class"]
    # 类名未确定时，继续按图像路径分组
    # （多类混合目录场景）；分组也认不出类名时才报错。

    # ---- 工作点：平台下发的 cnnParam.MinScore（默认 0.5，但平台可以改）----
    min_score = resolve_min_score(param)
    if abs(min_score - 0.5) > 1e-9:
        print(f"平台下发 cnnParam.MinScore={min_score} → 逐类阈值将映射到该值"
              f"（不再是 0.5）", flush=True)

    if not input_dir or not input_dir.is_dir():
        msg = f"输入目录不存在：{input_dir}"
        if raw_ip:
            tried = " | ".join(str(c) for c in input_candidates(raw_ip))
            msg += (f"\n  param.json 的 imagePath={raw_ip!r} 已按顺序尝试：{tried}"
                    f"\n  （规范 1.3 示例值 /imgs 是「相对 /input」的路径）")
        raise SystemExit(msg)

    # ---- 逐类配置（阈值的权威来源）----
    cfg = {}
    if Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    per_cls_all = cfg.get("classes", {})
    per_cfg = per_cls_all.get(cls, {}) if cls else {}
    if cls and cls not in per_cls_all:
        raise SystemExit(
            f"configs/per_class.yaml 里没有类 '{cls}' 的条目 —— "
            f"没有阈值就拒绝运行（阈值缺省 0 会把全图判成异常）。\n"
            f"可用类：{', '.join(sorted(per_cls_all))[:400]}")

    # ---- 逐图分组：param 类名（单类任务）优先；否则按路径类名分组（多类任务）----
    files = list(iter_images(input_dir))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"输入目录里没有图片：{input_dir}")

    # 文件名唯一时直接用于输出命名；同名图像使用相对路径区分，
    # 避免 pred.json 条目和 npy 分数图被覆盖。
    _stem_n = Counter(q.stem for q in files)
    _dup = sum(v - 1 for v in _stem_n.values() if v > 1)
    if _dup:
        print(f"  [warn] 输入里有 {_dup} 张图的文件名与别的图重复"
              f"（共 {len(files)} 张 / {len(_stem_n)} 个唯一名）→ "
              f"这些图的产物改用相对路径命名，避免互相覆盖", flush=True)

    def out_key(q: Path) -> str:
        """产物命名用的键：文件名唯一时就是文件名，否则带上级相对路径。"""
        if _stem_n[q.stem] <= 1:
            return q.name
        try:
            return str(q.relative_to(input_dir)).replace("\\", "/")
        except ValueError:
            return q.name

    # 平台图片名可能带 _picId 数字后缀。指标产物的键与 npy 文件名剥离该后缀，
    # /output 下的结果 JSON 和 reasoning.log 仍使用原图文件名。
    _PICID = re.compile(r"_\d+$")

    def _strip_picid(name: str) -> str:
        """剥掉文件名 stem 尾部的 `_<数字>`；保留父目录（dup-stem 的 key 带子目录）。"""
        p = Path(name)
        st = _PICID.sub("", p.stem)
        if not st:
            return name
        flat = st + p.suffix
        return flat if str(p.parent) == "." else (p.parent / flat).as_posix()

    _stripped_n = Counter(_strip_picid(out_key(q)) for q in files)
    if _dup := sum(v - 1 for v in _stripped_n.values() if v > 1):
        # 剥离后存在重名时记录警告，便于核对数据集命名。
        print(f"  [warn] 剥 _picId 后缀后有 {_dup} 个 key 重复 —— 按对齐规则仍剥离，"
              f"请核对数据集命名", flush=True)

    def pred_key(q: Path) -> str:
        """pred.json key / npy 名：无条件剥 `_picId` 后缀（平台评测对齐规则）。"""
        return _strip_picid(out_key(q))

    groups: dict[str, list[Path]] = {}
    if cls:
        groups[cls] = files
    else:
        unknown: list[Path] = []
        for f in files:
            c = class_from_path(f, input_dir)
            if c:
                groups.setdefault(c, []).append(f)
            else:
                unknown.append(f)
        if unknown:
            # 候选来源 2：图像尺寸映射
            smap = load_size_map()
            still: list[Path] = []
            for f in unknown:
                c = class_from_size(f, smap)
                if c:
                    groups.setdefault(c, []).append(f)
                else:
                    still.append(f)
            if groups and still:
                # 已识别类别的图像正常处理，其余图像记录错误并输出空结果。
                print(f"  [warn] {len(still)} 张图认不出类别（尺寸不在表内），将输出空结果："
                      f"{[p.name for p in still[:3]]}", flush=True)
                groups.setdefault("__unknown__", []).extend(still)
            elif not groups:
                # 候选来源 3：任务记忆库中的类名
                # 单类任务可从唯一候选记忆库的元数据读取类别。
                bc, why = class_from_bank(banks_dir, param, input_dir)
                if bc and bc in per_cls_all:
                    print(f"[info] param / 路径 / 尺寸表都没线索 → "
                          f"用记忆库自带类名 '{bc}'（{why}）", flush=True)
                    groups[bc] = still
                elif bc:
                    raise SystemExit(
                        f"记忆库里的类名 '{bc}' 不在 configs/per_class.yaml 里（{why}）。\n"
                        f"这说明该记忆库是**训练期就没认出类名**时用默认配置建的兜底库，\n"
                        f"不能用 —— 请重训这一类。"
                        f"\n可用类：{', '.join(sorted(per_cls_all))[:400]}")
                else:
                    raise SystemExit(
                        f"无法确定类别（param / 路径 / 尺寸表 / 记忆库都没线索）："
                        f"{[p.name for p in still[:3]]} …\n"
                        f"记忆库兜底为什么没生效：{why}\n"
                        f"尺寸表覆盖：{sorted(load_size_map().keys())[:8]} …\n"
                        f"请让 param.json 或目录路径带上类名。")
            else:
                print(f"[info] param 未给类名 → 按路径/尺寸分 {len(groups)} 组："
                      f"{sorted(groups)}", flush=True)
        else:
            print(f"[info] param 未给类名 → 按路径分 {len(groups)} 组：{sorted(groups)}",
                  flush=True)

    def load_runner(gcls: str):
        """载入某个类的 bank + 全部防呆校验，返回 runner。"""
        gcfg = per_cls_all.get(gcls)
        if gcfg is None:
            raise SystemExit(
                f"configs/per_class.yaml 里没有类 '{gcls}' 的条目 —— 拒绝运行。\n"
                f"可用类：{', '.join(sorted(per_cls_all))[:400]}")
        cs = sorted(banks_dir.glob(f"{gcls}*.pt"))
        if not cs:
            # 复现通道：镜像内没有该类的库 → 尝试从训练产物 output.bin 载入
            bin_p = find_output_bin(param, [input_dir,
                                            input_dir.parent if input_dir else None])
            if bin_p:
                ex = load_banks_from_bin(bin_p)
                if ex:
                    cs = sorted(ex.glob(f"{gcls}*.pt"))
                    if cs:
                        print(f"  [info] 从训练产物 {bin_p} 载入 {gcls} 的记忆库")
        if not cs:
            raise SystemExit(f"找不到类 {gcls!r} 的记忆库（在 {banks_dir} 里找 {gcls}*.pt）")
        if len(cs) > 1:
            print(f"  [warn] 类 {gcls} 有 {len(cs)} 个 bank 文件，取第一个：{cs[0].name}")
        r = BankRunner(cs[0], args.device, per_cfg=gcfg)
        # 双保险：bank 的 input_size 必须与 YAML 一致，防配置错档
        if gcfg.get("input_size") and int(gcfg["input_size"]) != int(r.meta["image_size"]):
            raise SystemExit(f"配置错档：YAML input_size={gcfg['input_size']} 但 "
                             f"bank={r.meta['image_size']}（{gcls}）")
        print(f"类={gcls} | bank={cs[0].name} | 输入={r.meta['image_size']} "
              f"resize={r.meta.get('resize_mode')} | 阈值={r.threshold:.4f} "
              f"min_area={r.min_area} 开/闭={r.open_k}/{r.close_k} | 设备={args.device}",
              flush=True)
        return r

    # ---- 逐图推理 ----
    # npy 指标产物（规范 1.4.1）：默认写到 <input>/pred/
    if _pred_dir is None:
        # 规范 1.4.1 明确要求 /input/pred/（平台固定把输入挂到 /input）
        _cand = Path("/input/pred")
        try:
            if Path("/input").is_dir():
                _cand.mkdir(parents=True, exist_ok=True)
                _pred_dir = _cand
        except Exception:                                   # noqa: BLE001
            _pred_dir = None
        if _pred_dir is None:                               # 本地模拟回退
            _pred_dir = (Path(input_dir) / "pred") if input_dir else (out_dir / "pred")
    pred = PredWriter(_pred_dir, enabled=not args.no_pred)
    print(f"npy 指标产物目录：{_pred_dir}"
          f"{'（已关闭）' if args.no_pred else ''}", flush=True)

    # 在逐图计时前加载模型并执行一次预热，初始化耗时不计入该计时窗口。
    runners: dict[str, BankRunner] = {}
    for _g in list(groups):
        if _g == "__unknown__":
            continue
        try:
            _r = load_runner(_g)
        except SystemExit as exc:
            # 该类记忆库不可用时记录错误并尝试输出空结果，其余类别继续处理。
            err_rep.write(f"{_g} 记忆库不可用 → 该类全部输出空结果", exc)
            runners[_g] = None
            continue
        runners[_g] = _r
        try:
            _sz = int(_r.meta["image_size"])
            _r.predict(np.zeros((_sz, _sz, 3), dtype=np.uint8))
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            print(f"  [info] 预热完成：{_g}（初始化开销已移出计时窗口）", flush=True)
        except Exception as exc:                            # noqa: BLE001
            err_rep.write(f"预热 {_g} 失败（不影响结果，但首图会变慢）", exc)

    # 流水线分工：解码和缩放在预取线程执行，模型前向在主线程执行，产物在写线程保存。
    # 预取线程不调用 CUDA；分数图在写任务中只读共享。
    # 写队列设有背压，退出前等待写任务结束。
    # OMNIAD_PIPE=0 或 OMNIAD_PREFETCH=0 关闭完整流水线；仍尝试单线程解码预取。
    # OMNIAD_WORKERS 控制解码线程数，默认 4，范围 1~4。
    _pipe_on = (os.environ.get("OMNIAD_PIPE", "1") != "0"
                and os.environ.get("OMNIAD_PREFETCH", "1") != "0")
    # OMNIAD_NPY512 默认启用长边 512 的分数图输出；设为 0 使用原图尺寸。
    # 目标尺寸按原图长宽比计算。
    _npy512 = os.environ.get("OMNIAD_NPY512", "1") != "0"
    _pf_pool = _wr_pool = None
    if _pipe_on:
        try:
            from concurrent.futures import ThreadPoolExecutor
            _n_workers = max(1, min(4, int(os.environ.get("OMNIAD_WORKERS", "4"))))
            # OMNIAD_WRITERS 控制写线程数，默认 1，范围 1~4。
            # 每图独立输出，计数通过锁保护。
            _n_writers = max(1, min(4, int(os.environ.get("OMNIAD_WRITERS", "1"))))
            _pf_pool = ThreadPoolExecutor(
                max_workers=_n_workers, thread_name_prefix="omniad-load")
            _wr_pool = ThreadPoolExecutor(
                max_workers=_n_writers, thread_name_prefix="omniad-write")
            print(f"  [info] 流水线已开启：解码+缩放 {_n_workers} 线程 ∥ 主线程前向 "
                  f"∥ 写产物 {_n_writers} 线程（OMNIAD_PIPE=0 可关闭）",
                  flush=True)
        except Exception as exc:                            # noqa: BLE001
            _pf_pool = _wr_pool = None
            print(f"  [warn] 流水线线程池创建失败（{exc}）→ 使用串行处理",
                  flush=True)
    else:
        try:
            from concurrent.futures import ThreadPoolExecutor
            _pf_pool = ThreadPoolExecutor(max_workers=1,
                                          thread_name_prefix="omniad-read")
            print("  [info] 解码预取已开启（OMNIAD_PIPE=1 可启用完整流水线）",
                  flush=True)
        except Exception as exc:                            # noqa: BLE001
            _pf_pool = None
            print(f"  [warn] 解码预取线程池创建失败（{exc}）→ 回退串行读图", flush=True)

    def _print_split_stats(cls_, d_, g_, c_):
        """将分段计时统计追加到 OMNIAD_SPLIT_OUT 指定的 JSONL 文件。"""
        try:
            out = Path(os.environ.get("OMNIAD_SPLIT_OUT",
                                      str(ROOT / "outputs" / "split_time.jsonl")))
            out.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "cls": cls_, "n": int(len(d_)),
                "dt_median": float(np.median(d_)), "dt_mean": float(d_.mean()),
                "alg_median": float(np.median(g_)), "alg_mean": float(g_.mean()),
                "dec_median": float(np.median(c_)), "dec_mean": float(c_.mean()),
                "alg_over100": int((g_ > 100).sum()),
                "dt_over100": int((d_ > 100).sum()),
            }
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:                                          # noqa: BLE001
            pass

    def _load_resize(runner_: BankRunner, p_: Path):
        """工作线程任务：解码 + fromarray + PIL 缩放（纯 CPU 图像操作，无 CUDA）。"""
        from PIL import Image as _PILImage

        rgb, _ = imread_rgb(p_)
        pil = _PILImage.fromarray(rgb)
        W, H = pil.size
        tw, th = runner_.ext.target_hw(W, H)
        if (W, H) != (tw, th):
            pil = pil.resize((tw, th), _PILImage.BILINEAR)
        return pil, (W, H)

    def _write_json_deferred(cfg_, score_map_, key_: str, gcls_: str, cnt_: dict,
                             rep_=None):
        """在写线程中提取多边形并保存结果 JSON。

        cfg_ 来自 predict(want_polygons=False)，包含阈值、面积和形态学参数、
        多边形近似精度、坐标缩放因子及图像级分数，共 8 项。
        提取后的坐标乘以 (sx,sy) 映射回原图；原图尺寸分支的缩放因子为 1。
        分数图与 npy 写任务共享，只读使用。多边形提取失败时记录错误并尝试写空结果。
        """
        try:
            thr_, ma_, ok_, ck_, eps_, sx_, sy_, gs_ = cfg_
            polys_ = score_map_to_polygons(
                score_map_, threshold=thr_, min_area=ma_,
                open_ksize=ok_, close_ksize=ck_, approx_eps_ratio=eps_)
            if (sx_, sy_) != (1.0, 1.0):
                polys_ = [[c * sx_ if i % 2 == 0 else c * sy_
                           for i, c in enumerate(seg)] for seg in polys_]
        except Exception as exc:                             # noqa: BLE001
            if rep_ is not None:
                rep_.write(f"{key_}: 写线程多边形失败 → 空结果", exc)
            else:
                print(f"  [error] {key_}: 写线程多边形失败 {exc} → 空结果", flush=True)
            polys_ = []
        try:
            write_result_json(out_dir, key_, polys_, category_name=gcls_)
        except Exception as exc:                             # noqa: BLE001
            if rep_ is not None:
                rep_.write(f"{key_}: 结果 JSON 写失败（该图无 JSON 产物！）", exc)
            else:
                print(f"  [error] {key_}: 结果 JSON 写失败 {exc}", flush=True)
        with cnt_["lock"]:
            cnt_["poly"] += 1 if polys_ else 0
            cnt_["empty"] += 0 if polys_ else 1

    log = ReasoningLog(out_dir)
    log.start()
    t_start = time.perf_counter()
    n_poly, n_empty, times = 0, 0, []
    # OMNIAD_SPLIT_TIME=1 时记录主循环耗时、predict 路径耗时和独立解码耗时。
    # 该诊断会额外同步解码一次，默认关闭；各项计时范围见下方采集位置。
    _split_time = os.environ.get("OMNIAD_SPLIT_TIME", "0") not in ("0", "", "false")
    _split_acc: list[tuple[float, float, float]] = []  # (dt总, alg前向, dec解码)
    # 流水线模式下计数由写任务更新，主线程在写任务结束后读取。
    import threading as _threading
    _cnt = {"poly": 0, "empty": 0, "lock": _threading.Lock()}
    # 记录已处理的输出键，任务异常时据此为剩余图片补充空产物。
    _processed: set[str] = set()

    def _safe_hw(q: Path):
        """读取占位 npy 所需的图像尺寸；读取失败时返回 None。"""
        try:
            return image_hw(q)
        except Exception:                                    # noqa: BLE001
            return None
    _wr_pending: list = []          # 写线程在途 future（背压用）
    seq = 0
    try:
        for gcls, gfiles in groups.items():
            if gcls == "__unknown__":
                # 未识别类别的图片写入空结果并记录错误，继续处理其他图片。
                for p in gfiles:
                    seq += 1
                    log.error("0x80100002", f"{p.name}: 无法确定类别，输出空结果")
                    err_rep.write(f"{p.name}: 无法确定类别 → 空结果")
                    write_result_json(out_dir, out_key(p), [], category_name="1")
                    # 占位图必须与该图同尺寸（否则平台按 GT 掩码对齐时会错位）
                    pred.add(pred_key(p), None, None, shape=image_hw(p))
                    n_empty += 1
                continue
            runner = runners[gcls]
            if runner is None:
                # 记忆库不可用时尝试生成空产物；原因已在加载阶段记录。
                for p in gfiles:
                    seq += 1
                    try:
                        write_result_json(out_dir, out_key(p), [], category_name=gcls)
                    except Exception as exc2:                  # noqa: BLE001
                        err_rep.write(f"{p.name}: 空结果 JSON 写失败", exc2)
                    try:
                        pred.add(pred_key(p), None, None, shape=_safe_hw(p))
                        _processed.add(out_key(p))
                    except Exception as exc2:                  # noqa: BLE001
                        err_rep.write(f"{p.name}: 占位 npy 写失败（该图无 npy 产物！）", exc2)
                    n_empty += 1
                    log.item(p.name, seq, 0.0, 0.0)
                continue
            if not gfiles:
                continue
            # 循环计时前提交第一张图片的解码和缩放任务。
            nxt = (_pf_pool.submit(_load_resize, runner, gfiles[0])
                   if _pf_pool is not None else None)
            for gi, p in enumerate(gfiles):
                seq += 1
                # 每张图开始时初始化计时变量，避免异常分支使用未绑定的值。
                _seg_alg = [0.0]
                _seg_dec = [0.0]
                # 在读取当前 future 前提交下一张的预取任务，避免解码失败阻断后续预取。
                fut, nxt = nxt, (
                    _pf_pool.submit(_load_resize, runner, gfiles[gi + 1])
                    if (_pf_pool is not None and gi + 1 < len(gfiles)) else None)
                # 预取与推理重叠，主循环耗时不代表完整解码时间。
                # 诊断模式额外执行一次同步解码并单独计时。
                if _split_time:
                    _t_dec0 = time.perf_counter()
                    try:
                        _load_resize(runner, p)
                    except Exception:                          # noqa: BLE001
                        pass
                    _seg_dec[0] = (time.perf_counter() - _t_dec0) * 1000
                t0 = time.perf_counter()
                gs = None
                try:
                    # 根据原图尺寸计算保持长宽比的分数图目标尺寸。
                    if _np512 := (_npy512 and fut is not None):
                        _pil, (_W, _H) = fut.result()
                        _th = 512 if _H >= _W else int(round(_H * 512 / _W))
                        _tw = int(round(_W * 512 / _H)) if _H >= _W else 512
                        _out_hw = (_th, _tw)
                        if _wr_pool is not None:
                            poly_cfg, score_map = runner.predict(
                                _pil, (_W, _H), want_polygons=False,
                                out_hw=_out_hw, image_min_score=min_score)
                            gs = poly_cfg[7]
                        else:
                            polys, score_map = runner.predict(
                                _pil, (_W, _H), out_hw=_out_hw)
                    elif _wr_pool is not None:
                        # 主线程返回分数图，多边形提取交给写线程。
                        poly_cfg, score_map = runner.predict(*fut.result(),
                                                             want_polygons=False)
                    elif fut is not None:
                        # 关闭完整流水线时仍可预取；此分支在主线程提取多边形。
                        polys, score_map = runner.predict(*fut.result())
                    elif _npy512:
                        rgb0, _ = imread_rgb(p)
                        _H0, _W0 = rgb0.shape[:2]
                        _th0 = 512 if _H0 >= _W0 else int(round(_H0 * 512 / _W0))
                        _tw0 = int(round(_W0 * 512 / _H0)) if _H0 >= _W0 else 512
                        polys, score_map = runner.predict(rgb0,
                                                          out_hw=(_th0, _tw0))
                    else:
                        polys, score_map = runner.predict(imread_rgb(p)[0])
                except Exception as exc:                       # noqa: BLE001
                    log.error("0x80100000", f"{p.name}: {exc}")
                    err_rep.write(f"{p.name}: 推理失败 → 空结果", exc)
                    # 分别尝试写入空 JSON 和占位分数图。
                    # 无法读取尺寸时，pred.add 使用 1×1 占位图。
                    try:
                        write_result_json(out_dir, out_key(p), [], category_name=gcls)
                    except Exception as exc2:                  # noqa: BLE001
                        err_rep.write(f"{p.name}: 空结果 JSON 写失败", exc2)
                    try:
                        pred.add(pred_key(p), None, None, shape=_safe_hw(p))
                        _processed.add(out_key(p))
                    except Exception as exc2:                  # noqa: BLE001
                        err_rep.write(f"{p.name}: 占位 npy 写失败（该图无 npy 产物！）", exc2)
                    continue
                # 记录从 t0 到 predict 返回的时间；包含可能发生的 future 等待。
                if _split_time:
                    _seg_alg[0] = (time.perf_counter() - t0) * 1000
                # 有写线程时异步保存产物，否则同步保存。
                # 在途写任务达到 8 个时等待最早任务，限制内存占用。
                if _wr_pool is not None:
                    while len(_wr_pending) >= 8:
                        # 读取写任务异常并记录，避免单个保存失败中断其他图片。
                        _e = _wr_pending[0].exception()
                        if _e is not None:
                            err_rep.write("写任务失败（背压检查时发现）", _e)
                        _wr_pending[:] = [f for f in _wr_pending if not f.done()]
                    _owt = out_key(p)
                    _wr_pending.append(_wr_pool.submit(
                        _write_json_deferred, poly_cfg, score_map, _owt,
                        gcls, _cnt, err_rep))
                    _wr_pending.append(_wr_pool.submit(
                        pred.add, pred_key(p), score_map,
                        getattr(runner, "threshold", None), min_score=min_score,
                        pixel_post=getattr(runner, "pixel_post", None),
                        image_agg=getattr(runner, "image_agg", None),
                        native512=_npy512, image_score=gs))
                    _processed.add(_owt)
                else:
                    write_result_json(out_dir, out_key(p), polys, category_name=gcls)
                    pred.add(pred_key(p), score_map, getattr(runner, "threshold", None),
                             min_score=min_score,
                             pixel_post=getattr(runner, "pixel_post", None),
                             image_agg=getattr(runner, "image_agg", None),
                             native512=_npy512)
                    _processed.add(out_key(p))
                dt = (time.perf_counter() - t0) * 1000
                times.append(dt)
                # 诊断模式下追加三项计时。主循环耗时包含预取等待及写任务提交等开销。
                if _split_time:
                    _split_acc.append((dt, _seg_alg[0] if _seg_alg else float("nan"),
                                       _seg_dec[0] if _seg_dec else float("nan")))
                if _wr_pool is None:
                    n_poly += 1 if polys else 0
                    n_empty += 0 if polys else 1
                log.item(p.name, seq, dt, dt)
                if seq % 50 == 0:
                    print(f"  {seq}/{len(files)} … 中位 {np.median(times):.1f}ms", flush=True)
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        if _split_time and _split_acc:
            _d = np.array([a[0] for a in _split_acc])
            _g = np.array([a[1] for a in _split_acc])
            _c = np.array([a[2] for a in _split_acc])
            print(f"  [分段] n={len(_d)}总dt中位 {np.median(_d):.1f}ms | "
                  f"前向中位 {np.median(_g):.1f}ms | 解码中位 {np.median(_c):.1f}ms",
                  flush=True)
            _print_split_stats(gcls, _d, _g, _c)
        if _wr_pool is not None:
            # 排空写线程：npy/JSON 全部落盘后才能 finalize（进程退不掉 = 平台判失败）
            for _f in _wr_pending:
                try:
                    _e = _f.exception()
                    if _e is not None:
                        err_rep.write("写任务失败（收尾排空时发现）", _e)
                except Exception:                            # noqa: BLE001
                    pass
            _wr_pool.shutdown(wait=True)
        try:
            _pj = pred.finalize()
            print(f"pred.json 已写出：{_pj}（{len(pred.entries)} 条）"
                  if _pj else "（npy 产物已关闭）", flush=True)
            log.close(True)
        except Exception as exc:                             # noqa: BLE001
            log.error("0x80100001", f"pred.json finalize 失败: {exc}")
            err_rep.write("pred.json finalize 失败（无 pred.json 产物！）", exc)
            log.close(False)
    except Exception as exc:                                 # noqa: BLE001
        # 任务异常时先等待已提交的写任务，再尝试为未处理图片补充空产物。
        # 错误写入日志，按部分结果收尾。
        print(f"\n[fatal] 任务级异常：{exc}", flush=True)
        log.error("0x80100001", str(exc))
        err_rep.write(f"任务级异常（后续图全部补空产物）", exc)
        try:
            if _wr_pool is not None:
                for _f in _wr_pending:
                    try:
                        _e = _f.exception()
                        if _e is not None:
                            err_rep.write("写任务失败（fatal 排空时发现）", _e)
                    except Exception:                        # noqa: BLE001
                        pass
                _wr_pool.shutdown(wait=True)
        except Exception as exc2:                            # noqa: BLE001
            err_rep.write("写线程排空失败", exc2)
        _filled = 0
        for _g, _fl in groups.items():
            _cat = "1" if _g == "__unknown__" else _g
            for q in _fl:
                _k = out_key(q)
                if _k in _processed:
                    continue
                try:
                    write_result_json(out_dir, _k, [], category_name=_cat)
                except Exception as exc2:                    # noqa: BLE001
                    err_rep.write(f"补空 JSON 失败 {_k}", exc2)
                try:
                    pred.add(pred_key(q), None, None, shape=_safe_hw(q))
                    _processed.add(_k)
                    _filled += 1
                except Exception as exc2:                    # noqa: BLE001
                    err_rep.write(f"补空 npy 失败 {_k}", exc2)
        log.close(False)
        print(f"[fatal] 已给 {_filled} 张未处理图补空产物，任务按部分结果收尾。"
              f"（异常已记入 reasoning.log 与 error_report.txt）", flush=True)
    finally:
        # 线程池收尾：读线程 wait=False（最多丢一次空转），写线程上面已排空
        if _pf_pool is not None:
            _pf_pool.shutdown(wait=False)

    if times:
        t = np.array(times)
        if _wr_pool is not None:
            # 写任务全部结束后读取最终多边形计数。
            n_poly, n_empty = _cnt["poly"], _cnt["empty"]
        print(f"\n完成 {len(files)} 张 | 有缺陷 {n_poly} / 空 {n_empty}")
        print(f"单图耗时：中位 {np.median(t):.1f}ms | 均值 {t.mean():.1f}ms | "
              f"最坏 {t.max():.1f}ms  ← 100ms 悬崖看这里")
    _s = err_rep.summary()
    if _s:
        print(_s, flush=True)
    print(f"结果目录：{out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
