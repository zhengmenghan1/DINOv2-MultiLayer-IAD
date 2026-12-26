#!/usr/bin/env python3
"""平台训练入口：cd /root && python train.py。

从 /input/original/input_data/ 读取 param.json 和正常训练图，兼容 /input
直接挂载、嵌套目录、类目录、good/OK 标签目录及单类平铺布局。

产物写入 /output/：banks/ 保存逐类记忆库和索引，output.bin 为记忆库
压缩包；state.txt、train_summary.json 和 diag.json 记录进度及诊断信息。
训练失败时，output.bin 保存 READ_ME_FIRST.txt、error.txt 和 diag.json，
仅用于诊断，不能作为模型使用。

主干保持冻结，仅用正常训练图构建记忆库，不读取测试图或掩码。
日志中的 loss 为当前图像 patch 特征的平均 L2 范数，不表示优化损失；
lr 固定为 0，memory 记录 GPU 峰值显存。

CUDA 和 Conv2d 在子进程中探测，以隔离缺库或驱动异常造成的进程中止。
探测失败或超时后使用 CPU；OMNIAD_FORCE_CPU=1 可直接指定 CPU。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from contextlib import contextmanager
from pathlib import Path

TOOL_DIR = Path("/home/apps/ats-reasoning-tool")
sys.path.insert(0, str(TOOL_DIR))
os.chdir(TOOL_DIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from src.models.featbank.vit import DINO_LAYERS_DEFAULT, PatchBank, ViTFeatureExtractor  # noqa: E402
from src.platform.train_log import TrainStateLog  # noqa: E402
from tools.run_inference import guess_class_from_param  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
OUT = Path("/output")
MAX_POOL = 400000
BANK_SIZE = 8192
BANK_METHOD = "random"
SEED = 0

FALLBACK_CFG = {
    "input_size": 518,
    "backbone": "vit_small_patch14_reg4_dinov2.lvd142m",
    "layers": [2, 5, 8, 11],
    "resize_mode": "square",
    "threshold": 0.5,
    "sigma": 1.0,
    "min_area": 0,
}
LABEL_DIRS = {"ok", "good", "normal", "ng", "defect", "defects", "bad",
              "okimages", "goodimages", "0", "1", "train", "test", "images"}

# 各类训练集图片数量（取自 Omni-AD-30 官方 release；27/30 类数量唯一）
TRAIN_COUNTS = {
    "air_conditioner_filter": 230, "battery_piece": 106, "battery_tab2": 88,
    "button1": 51, "capacitor1": 59, "capacitor3": 52, "ceramic_wafer": 144,
    "character_string": 280, "chip1": 118, "cloth3": 10, "coffee_cup_lid1": 81,
    "dumplings2": 117, "ice_cream_stick": 29, "infusion_bottle_bottom5": 49,
    "infusion_pipe_interface2": 34, "iron_lattice": 45, "led": 53,
    "lunch_box_lid": 12, "nameplate7": 6, "remote_control": 54,
    "resistance13": 23, "screw_thread": 23, "silicon_piece1": 44,
    "solar_panel": 30, "spindle_top": 20, "wafer2": 23, "webbing": 19,
    "work_piece12": 35, "work_piece14": 124, "work_piece7": 293,
}

# 30 类训练图原生尺寸（WxH）——与 TRAIN_COUNTS 联合可唯一区分所有类
#（图数撞车时用尺寸反查：resistance13/screw_thread/wafer2 都是 23 张，但尺寸完全不同）
NATIVE_SIZES = {
    "air_conditioner_filter": "512x512", "battery_piece": "1054x256",
    "battery_tab2": "505x150", "button1": "1500x1500",
    "capacitor1": "600x360", "capacitor3": "512x512",
    "ceramic_wafer": "3170x2725", "character_string": "603x83",
    "chip1": "1131x1103", "cloth3": "3072x2048",
    "coffee_cup_lid1": "1325x1325", "dumplings2": "1277x1295",
    "ice_cream_stick": "2600x310", "infusion_bottle_bottom5": "1000x800",
    "infusion_pipe_interface2": "324x432", "iron_lattice": "1058x581",
    "led": "340x340", "lunch_box_lid": "1400x1400",
    "nameplate7": "1390x716", "remote_control": "2900x1230",
    "resistance13": "480x240", "screw_thread": "3072x2048",
    "silicon_piece1": "1000x2000", "solar_panel": "241x544",
    "spindle_top": "1735x1735", "wafer2": "1481x1294",
    "webbing": "1950x245", "work_piece12": "2180x2180",
    "work_piece14": "664x664", "work_piece7": "401x401",
}

# 全局诊断容器：每个阶段的状态/耗时都会记录进来，失败时打包成 output.bin 给用户下载
DIAG: dict = {"phases": [], "env": {}, "input": {}, "resolved": {}, "warns": []}


def banner(msg: str) -> None:
    print(f"[omniad] {msg}", flush=True)


def log_machine_env(device: str) -> None:
    """记录 CPU、可用核数、内存、GPU 和软件版本到训练日志及 diag.json。

    环境探测失败时跳过，不中断训练。
    """
    def _get_cpu_model() -> str:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:                                   # noqa: BLE001
            pass
        return ""

    def _get_mem_gb() -> str:
        try:
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        return f"{int(line.split()[1]) / 1024 / 1024:.1f} GB"
        except Exception:                                   # noqa: BLE001
            pass
        return ""

    try:
        cpu_model = _get_cpu_model()
        n_logical = os.cpu_count() or 0
        try:
            n_avail = len(os.sched_getaffinity(0))
        except Exception:                                   # noqa: BLE001
            n_avail = n_logical
        mem_gb = _get_mem_gb()
        gpu_line = ""
        try:
            if device.startswith("cuda") and torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                gpu_line = (f"{p.name} | 显存 {p.total_memory / 1024 ** 3:.1f} GB"
                            f" | SM {p.multi_processor_count}")
                DIAG["env"]["gpu_mem_gb"] = round(p.total_memory / 1024 ** 3, 1)
        except Exception:                                   # noqa: BLE001
            pass
        DIAG["env"].update({
            "cpu": cpu_model or "未知",
            "cpu_logical": n_logical,
            "cpu_available": n_avail,
            "mem_total": mem_gb,
        })
        banner("──── 机器环境 ────")
        banner(f"CPU: {cpu_model or '未知'} | 逻辑核 {n_logical} | 可用核 {n_avail}")
        if mem_gb:
            banner(f"内存: {mem_gb}")
        banner(f"GPU: {gpu_line or f'无（device={device}）'}")
        banner(f"python={DIAG['env'].get('python', '?')} torch={torch.__version__}")
        banner("──────────────────")
    except Exception as e:                                  # noqa: BLE001
        banner(f"机器环境探测失败（不影响训练）：{e}")


@contextmanager
def phase(name: str):
    """阶段上下文：开始/结束/失败都记入 DIAG["phases"] 并打印。"""
    t0 = time.perf_counter()
    DIAG["phases"].append({"phase": name, "status": "running",
                           "t_start": round(time.perf_counter() / 1000, 1)})
    banner(f"▶ 阶段开始：{name}")
    try:
        yield
    except BaseException as e:  # noqa: BLE001
        DIAG["phases"][-1].update({"status": "FAIL", "error": f"{type(e).__name__}: {e}",
                                   "sec": round(time.perf_counter() - t0, 1)})
        banner(f"✘ 阶段失败：{name} → {type(e).__name__}: {e}")
        raise
    else:
        DIAG["phases"][-1].update({"status": "ok",
                                   "sec": round(time.perf_counter() - t0, 1)})
        banner(f"✔ 阶段完成：{name}（{round(time.perf_counter() - t0, 1)}s）")


def find_input_dir() -> Path:
    for c in (Path("/input/original/input_data"), Path("/input")):
        if (c / "images" / "train").is_dir():
            return c
    base = Path("/input")
    if base.exists():
        for cur, dirs, _files in os.walk(base):
            rel = Path(cur).relative_to(base)
            if len(rel.parts) > 3:
                dirs[:] = []
                continue
            if Path(cur, "images", "train").is_dir():
                banner(f"兜底找到训练目录：{cur}")
                return Path(cur)
    raise RuntimeError(
        "找不到训练数据：应有 /input/original/input_data/images/train/"
        "（或任意含 images/train 的层级）。/input 实际内容见 diag.json 的 input.tree。")


def diag_input(root: Path) -> None:
    try:
        tree = []
        for cur, dirs, files in os.walk(root):
            rel = Path(cur).relative_to(root)
            if len(rel.parts) > 3:
                dirs[:] = []
                continue
            tree.append({"dir": str(rel), "dirs": dirs[:12], "n_files": len(files),
                         "files": files[:8]})
        DIAG["input"] = {"root": str(root), "exists": root.exists(), "tree": tree}
        banner(f"input={root} exists={root.exists()}")
        for t in tree:
            banner(f"  {t['dir'] or '.'} | dirs={t['dirs']} | n_files={t['n_files']} {t['files']}")
        p = root / "param.json"
        DIAG["param"] = p.read_text(encoding="utf-8", errors="ignore")[:800] if p.exists() else None
        banner(f"param.json = {DIAG['param']}")
    except Exception as e:  # noqa: BLE001
        banner(f"diag_input 失败: {e}")


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def match_by_count(n_img: int, all_classes: dict) -> tuple[str | None, str]:
    hits = [c for c, n in TRAIN_COUNTS.items() if n == n_img and c in all_classes]
    if len(hits) == 1:
        return hits[0], f"count={n_img}"
    if len(hits) > 1:
        return None, f"count={n_img} 命中多个类（{hits}）"
    return None, f"count={n_img} 无匹配"


def _img_native_size(p: Path) -> str:
    """读取图片头中的 WxH，失败时返回空串。"""
    try:
        from PIL import Image
        with Image.open(p) as im:
            return f"{im.width}x{im.height}"
    except Exception:
        return ""


def _majority_size(imgs: list[Path], sample: int = 6) -> str:
    sizes = []
    for p in imgs[:sample]:
        s = _img_native_size(p)
        if s:
            sizes.append(s)
    if not sizes:
        return ""
    return max(set(sizes), key=sizes.count)


def match_by_count_size(n_img: int, imgs: list[Path], all_classes: dict
                        ) -> tuple[str | None, str]:
    """先按图数，撞车时用原生图尺寸区分（(数量,尺寸) 组合对 30 类唯一）。"""
    hits = [c for c, n in TRAIN_COUNTS.items() if n == n_img and c in all_classes]
    if len(hits) == 1:
        return hits[0], f"count={n_img}"
    if len(hits) > 1:
        ms = _majority_size(imgs)
        if ms:
            hits2 = [c for c in hits if NATIVE_SIZES.get(c) == ms]
            if len(hits2) == 1:
                return hits2[0], f"count={n_img}+size={ms}"
            return None, f"count={n_img} 命中多个类（{hits}），尺寸={ms} 仍无法区分"
        return None, f"count={n_img} 命中多个类（{hits}）"
    return None, f"count={n_img} 无匹配"


def resolve_class(dir_name: str, all_classes: dict, param: dict,
                  path: Path) -> tuple[str | None, str]:
    names = list(all_classes.keys())
    if dir_name in all_classes:
        return dir_name, "exact"
    for c in names:
        if c.lower() == dir_name.lower():
            return c, "case"
    n2 = _norm(dir_name)
    if n2 in LABEL_DIRS:
        for parent in path.parents:
            for c in names:
                if c.lower() == parent.name.lower():
                    return c, f"parent-of-label({parent.name})"
        guessed = guess_class_from_param(param or {})
        if guessed:
            return guessed, "param-after-label"
        return None, f"label-dir({dir_name})"
    if len(n2) >= 4:
        for c in names:
            cn = _norm(c)
            if cn and (cn in n2 or n2 in cn):
                return c, "fuzzy"
    s = str(path).lower()
    hits = [c for c in names if c.lower() in s]
    if len(hits) == 1:
        return hits[0], "path"
    guessed = guess_class_from_param(param or {})
    if guessed:
        return guessed, "param"
    return None, "unresolved"


def unresolved_fatal(what: str, n_img: int, imgs: list[Path],
                     why: str, note: str, all_classes: dict) -> RuntimeError:
    """构造类别解析失败的异常，附带图数、原生尺寸和候选类别。

    禁止在类别未知时使用默认配置建库，避免类别、主干或输入尺寸与推理配置不匹配。
    """
    ms = _majority_size(imgs)
    names = sorted(all_classes.keys())
    return RuntimeError(
        f"类名解析失败：{what}（{n_img} 张图，多数尺寸={ms or '未知'}）\n"
        f"  已尝试：目录名精确 / 忽略大小写 / 父目录 / param.json / 模糊 / 路径包含\n"
        f"           → 依据={why}\n"
        f"  图数反查 → {note}\n"
        f"  仍然认不出 ⇒ **拒绝用默认配置建库**（那会产出一个 category 是假名字、\n"
        f"  且 input_size/backbone 与逐类配置不一致的废库，训练日志却显示成功）。\n"
        f"  怎么处理：让数据集目录名或 param.json 带上类名；30 个合法类名是\n"
        f"    {', '.join(names)}\n"
        f"  若平台数据集的图数/尺寸与本地不一致，请核对后重建该数据集再训练。")


def collect_classes(train_root: Path, param: dict, all_classes: dict
                    ) -> tuple[dict[str, list[Path]], list[str]]:
    warns: list[str] = []
    classes: dict[str, list[Path]] = {}
    for d in sorted(train_root.iterdir()):
        if not d.is_dir():
            continue
        base = d / "good" if (d / "good").is_dir() else d
        imgs = [p for p in sorted(base.rglob("*"))
                if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if not imgs:
            continue
        cls, why = resolve_class(d.name, all_classes, param, d)
        if cls is None:
            by_n, note = match_by_count_size(len(imgs), imgs, all_classes)
            if by_n:
                warns.append(f"目录 '{d.name}' 认不出类名（{why}）→ 按图数反查为 '{by_n}'（{note}）")
                cls, why = by_n, f"match-by-{note}"
            else:
                raise unresolved_fatal(f"目录 '{d.name}'", len(imgs), imgs, why,
                                       note, all_classes)
        classes.setdefault(cls, []).extend(imgs)
        banner(f"目录 '{d.name}' → 类 '{cls}'（依据={why}，{len(imgs)} 张）")
    flat = [p for p in sorted(train_root.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if flat:
        cls = (guess_class_from_param(param or {})
               or (all_classes.get("default_class") if isinstance(all_classes, dict) else None))
        why = "param"
        if not cls:
            by_n, note = match_by_count_size(len(flat), flat, all_classes)
            if by_n:
                cls, why = by_n, f"match-by-{note}"
                warns.append(f"平铺图片且 param.json 无类名 → 按图数反查为 '{cls}'（{note}）")
            else:
                raise unresolved_fatal(f"平铺图片目录 {train_root}", len(flat), flat,
                                       f"param.json 无类名（why=param）", note,
                                       all_classes)
        classes.setdefault(cls, []).extend(flat)
        banner(f"平铺图片 {len(flat)} 张 → 类 '{cls}'（依据={why}）")
    if not classes:
        raise RuntimeError(f"images/train 里没有图片：{train_root}")
    return classes, warns


def pick_device(probe_timeout: int = 90) -> str:
    """在子进程中验证 CUDA 和卷积算子；失败时返回 CPU。"""
    if os.environ.get("OMNIAD_FORCE_CPU") == "1":
        banner("OMNIAD_FORCE_CPU=1 → 强制 CPU")
        return "cpu"
    try:
        if not torch.cuda.is_available():
            banner("CUDA 不可用 → CPU")
            return "cpu"
    except Exception as e:  # noqa: BLE001
        banner(f"⚠️ torch.cuda.is_available() 异常（{e}）→ CPU")
        return "cpu"
    # 探针必须包含 Conv2d：ViT 的 patch embedding 就是 Conv2d，会加载
    # libcudnn_cnn_infer.so.8；缺库可能直接中止进程，主进程无法捕获。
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
            return "cuda"
        banner(f"⚠️ CUDA 探针失败（含卷积算子）→ 改用 CPU：{(r.stderr or '')[-300:]}")
        return "cpu"
    except subprocess.TimeoutExpired:
        banner(f"⚠️ CUDA 探针 {probe_timeout}s 未返回（疑似驱动/算力不匹配挂死）→ 改用 CPU")
        return "cpu"
    except Exception as e:  # noqa: BLE001
        banner(f"⚠️ CUDA 探针异常（{e}）→ 改用 CPU")
        return "cpu"


def build_one(cls: str, imgs: list[Path], per_cfg: dict, device: str,
              log: TrainStateLog) -> dict:
    size = int(per_cfg["input_size"])
    backbone = per_cfg["backbone"]
    layers = list(per_cfg.get("layers", DINO_LAYERS_DEFAULT))
    resize_mode = per_cfg.get("resize_mode", "square")
    thr = per_cfg.get("threshold")
    if thr is None:
        raise RuntimeError(f"configs/per_class.yaml 缺少 '{cls}' 的 threshold")

    ext = ViTFeatureExtractor(backbone, tuple(layers), size, device,
                              resize_mode=resize_mode)
    n_train = len(imgs)
    cap = max(1, MAX_POOL // n_train)
    with Image.open(imgs[0]) as _im:
        _tw, _th = ext.target_hw(*_im.size)
    grid_area = max(1, (_tw // ext.patch) * (_th // ext.patch))

    chunks = []
    # 解码与缩放在 CPU 工作线程执行，与当前图的 GPU 前向重叠。
    # 按原顺序读取预取结果，特征提取仍在主线程。
    # OMNIAD_PREFETCH=0 可关闭预取；线程池创建失败时使用串行路径。
    def _load_small(p_: Path):
        """工作线程任务：解码 + 条件 convert + 缩放到目标尺寸（纯 CPU 图像操作）。"""
        with Image.open(p_) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            else:
                im.load()
            W, H = im.size
            tw, th = ext.target_hw(W, H)
            if (W, H) != (tw, th):
                im = im.resize((tw, th), Image.BILINEAR)
        return im

    _pf_pool = None
    if os.environ.get("OMNIAD_PREFETCH", "1") != "0":
        try:
            from concurrent.futures import ThreadPoolExecutor
            _pf_pool = ThreadPoolExecutor(max_workers=1,
                                          thread_name_prefix="omniad-train")
            print(f"    [{cls}] 训练解码预取已开启", flush=True)
        except Exception as _exc:                           # noqa: BLE001
            _pf_pool = None
            print(f"    [{cls}] 解码预取线程池创建失败（{_exc}）→ 串行读图", flush=True)
    try:
        _nxt = _pf_pool.submit(_load_small, imgs[0]) if _pf_pool is not None else None
        for i, p in enumerate(imgs, 1):
            t0 = time.perf_counter()
            _fut, _nxt = _nxt, (_pf_pool.submit(_load_small, imgs[i])
                                if (_pf_pool is not None and i < len(imgs)) else None)
            try:
                if _fut is not None:
                    arr, _ = ext.patches(_fut.result(), per_image_cap=cap)
                else:
                    with Image.open(p) as im:
                        arr, _ = ext.patches(im, per_image_cap=cap)
            except Exception:
                # 预取失败时串行重读当前图；串行路径失败则继续抛出异常。
                if _fut is not None:
                    with Image.open(p) as im:
                        arr, _ = ext.patches(im, per_image_cap=cap)
                else:
                    raise
            chunks.append(arr)
            log._batch_idx = i
            log.emit(loss=float(np.mean(np.linalg.norm(arr, axis=1))),
                     epoch=1, dt=time.perf_counter() - t0)
            if i % 50 == 0:
                print(f"    [{cls}] {i}/{n_train} …", flush=True)
    finally:
        if _pf_pool is not None:
            _pf_pool.shutdown(wait=False)
    P = np.concatenate(chunks, axis=0)
    del chunks
    n_candidate = int(P.shape[0])

    bank = PatchBank(BANK_SIZE, method=BANK_METHOD, seed=SEED)
    bank.build(P, verbose=False)
    del P
    meta = {
        "category": cls, "image_size": size, "resize_mode": resize_mode,
        "backbone": backbone, "layers": layers,
        "bank_size": min(BANK_SIZE, n_candidate), "bank_method": BANK_METHOD,
        "n_train": n_train, "per_image_cap": cap, "n_candidate": n_candidate,
        "coverage": cap / grid_area, "threshold": float(thr),
        "sigma": float(per_cfg.get("sigma", 1.0)),
        "min_area": int(per_cfg.get("min_area", 0)),
    }
    ext.model.cpu()
    del ext
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"bank": bank.bank.cpu().half(), "meta": meta}


def write_outputs(log: TrainStateLog, index: list, summary: list, warns: list,
                  t_start: float, device: str) -> None:
    (OUT / "banks" / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT / "output.bin", "w", zipfile.ZIP_STORED) as z:
        for p in sorted((OUT / "banks").iterdir()):
            z.write(p, p.name)
    (OUT / "train_summary.json").write_text(
        json.dumps({"classes": summary, "total_sec": round(time.perf_counter() - t_start, 1),
                    "device": device, "warns": warns, "phases": DIAG["phases"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log.finish()
    log.close()
    print(f"训练完成：{len(summary)} 类 / {sum(s['n_train'] for s in summary)} 图，"
          f"总耗时 {time.perf_counter() - t_start:.0f}s → /output", flush=True)


def write_diag_package(err_tb: str) -> None:
    """失败也产出 output.bin（内容=诊断报告），让用户能直接下载看到错误。"""
    try:
        (OUT / "error.txt").write_text(err_tb, encoding="utf-8")
        (OUT / "diag.json").write_text(
            json.dumps(DIAG, ensure_ascii=False, indent=2), encoding="utf-8")
        readme = (
            "⚠️ 这不是模型文件！\n\n"
            "本次训练失败，这个 output.bin 是**诊断报告包**，里面是：\n"
            "  - READ_ME_FIRST.txt（本文件）\n  - error.txt（错误与堆栈）\n"
            "  - diag.json（环境/输入目录/类名解析/各阶段状态）\n\n"
            "把它发给开发侧即可定位问题。正常训练的 output.bin 是 zip，内含 *.pt + index.json。\n")
        (OUT / "READ_ME_FIRST.txt").write_text(readme, encoding="utf-8")
        if (OUT / "output.bin").exists():
            banner("已有真实 output.bin，不覆盖（诊断另见 error.txt/diag.json）")
            return
        with zipfile.ZipFile(OUT / "output.bin", "w", zipfile.ZIP_STORED) as z:
            z.writestr("READ_ME_FIRST.txt", readme)
            z.writestr("error.txt", err_tb)
            z.writestr("diag.json", json.dumps(DIAG, ensure_ascii=False, indent=2))
        banner("⚠️ 已生成诊断版 output.bin（内含错误报告，非模型）——请下载并回传")
    except Exception as e:  # noqa: BLE001
        banner(f"诊断包写入失败：{e}")


def run() -> int:
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    DIAG["env"] = {"python": sys.version.split()[0]}

    with phase("0-启动与日志初始化"):
        log = TrainStateLog(OUT / "state.txt")
        log._total_batches = 1
        log._batch_idx = 1
        log.emit(loss=0.0, epoch=1, dt=0.0)
        banner("state.txt 已写入首行（任务已启动）")

    with phase("1-设备选择（含 CUDA 卷积探针）"):
        device = pick_device()
        DIAG["env"]["device"] = device
        banner(f"torch={torch.__version__} device={device}")
        if device.startswith("cuda"):
            DIAG["env"]["gpu"] = torch.cuda.get_device_name(0)
            banner(f"gpu={DIAG['env']['gpu']}")
        log_machine_env(device)   # 记录训练环境

    with phase("2-定位训练数据"):
        input_dir = find_input_dir()
        diag_input(input_dir)

    with phase("3-读取参数与配置"):
        param_path = input_dir / "param.json"
        param = json.loads(param_path.read_text(encoding="utf-8")) if param_path.exists() else {}
        cfg_path = TOOL_DIR / "configs" / "per_class.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        per_cls_all = cfg.get("classes", {})
        banner(f"已加载 per_class.yaml：{len(per_cls_all)} 个类")

    with phase("4-扫描数据并解析类名"):
        classes, warns = collect_classes(input_dir / "images" / "train", param, per_cls_all)
        DIAG["warns"] = warns
        DIAG["resolved"] = {k: len(v) for k, v in classes.items()}
        for w in warns:
            banner(f"⚠️ {w}")
        total_imgs = sum(len(v) for v in classes.values())
        print(f"设备={device} | 类={sorted(classes)} | 总图数={total_imgs}"
              + (f" | 告警={len(warns)}" if warns else ""), flush=True)

    (OUT / "banks").mkdir(parents=True, exist_ok=True)
    index, summary = [], []
    with phase("5-逐类建库"):
        log._total_batches = total_imgs
        for cls, imgs in classes.items():
            per_cfg = per_cls_all.get(cls) or dict(FALLBACK_CFG)
            if cls not in per_cls_all:
                banner(f"⚠️ '{cls}' 不在 per_class.yaml → 用兜底配置 "
                       f"{FALLBACK_CFG['input_size']}px（任务能完成，但结果非最优）")
            print(f"[{cls}] n_train={len(imgs)} "
                  f"cfg={per_cfg.get('input_size')}px/{per_cfg['backbone'].split('.')[0]}",
                  flush=True)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            r = build_one(cls, imgs, per_cfg, device, log)
            name = f"{cls}_sq{r['meta']['image_size']}_final.pt"
            path = OUT / "banks" / name
            torch.save(r, path)
            file_mb = round(path.stat().st_size / 1e6, 1)
            index.append(dict(r["meta"], file=name, file_mb=file_mb))
            summary.append({"category": cls, "n_train": len(imgs),
                            "bank": name, "sec": round(time.perf_counter() - t0, 1)})
            print(f"    → {name} bank={r['meta']['bank_size']} {file_mb}MB", flush=True)

    with phase("6-写产出（index/output.bin/summary）"):
        write_outputs(log, index, summary, warns, t_start, device)
    return 0


def main() -> int:
    try:
        return run()
    except BaseException as e:  # noqa: BLE001
        tb = traceback.format_exc()
        banner(f"❌ 训练失败：{type(e).__name__}: {e}")
        print(tb, flush=True)
        write_diag_package(f"{type(e).__name__}: {e}\n\n{tb}")
        # 退出码 0：让平台把任务判为"完成"，用户才能点「下载」拿到诊断报告
        return 0


if __name__ == "__main__":
    sys.exit(main())
