"""合规运行时守卫（对应 COMPLIANCE.md 的 C 段）。

设计原则：通过运行时检查验证模型状态，而不是依赖调用方记住每个约定。
推理入口必须包在 `frozen_inference(model)` 里，一旦有任何参数/缓冲被改动，
调用结束时会直接抛 ComplianceViolation。
"""

from __future__ import annotations

import contextlib
import hashlib
from typing import Iterable

import numpy as np


class ComplianceViolation(RuntimeError):
    """违反赛题约束时抛出。"""


# --------------------------------------------------------------------------
# C1 / C2 / C3：推理完全冻结
# --------------------------------------------------------------------------
def _tensor_signature(model) -> str:
    """模型全部参数 + 缓冲区的指纹，用于检测推理期间是否被改动。"""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        arr = t.detach().to("cpu").contiguous().numpy()
        h.update(name.encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _assert_eval_mode(model) -> None:
    if model.training:
        raise ComplianceViolation(
            "模型处于 train 模式 → 违反约束5（推理时状态必须冻结）。"
            "请在推理前调用 model.eval()。"
        )
    bad = [n for n, m in model.named_modules() if getattr(m, "training", False)]
    if bad:
        raise ComplianceViolation(f"以下子模块仍为 train 模式，违反约束5: {bad[:5]}")


@contextlib.contextmanager
def frozen_inference(model):
    """推理上下文：强制 eval + no_grad，并在结束后校验模型状态未被改动。

    用法：
        with frozen_inference(model):
            score_map = model(img)

    如果期间发生 BN 统计量更新、memory bank 写入或其他参数修改，退出时抛错。
    """
    import torch

    _assert_eval_mode(model)
    before = _tensor_signature(model)

    with torch.no_grad():
        yield model

    after = _tensor_signature(model)
    if before != after:
        raise ComplianceViolation(
            "推理期间模型参数/缓冲区发生变化 → 违反约束5（禁止任何 test-time adaptation）。"
            "常见原因：忘记 no_grad、BN 被更新、memory bank 被写入。"
        )


def assert_readonly_bank(bank) -> None:
    """校验 memory bank 在推理期只读。"""
    import torch

    if isinstance(bank, torch.Tensor):
        if bank.requires_grad:
            raise ComplianceViolation("memory bank 仍带梯度，推理期可能被更新 → 违反约束5")
        if bank.grad is not None:
            raise ComplianceViolation("memory bank 存在梯度 → 违反约束5（bank 必须只读）")


# --------------------------------------------------------------------------
# C6：推理期不得接触任何异常信息
# --------------------------------------------------------------------------
FORBIDDEN_INFER_KEYS = {
    "label", "labels", "is_anomalous", "mask", "mask_path", "gt",
    "ground_truth", "gt_path", "anomaly_score_gt", "bbox", "defect_type",
    "defect_score", "ng",
}

FORBIDDEN_PATH_PARTS = {"ground_truth", "groundtruth"}


def assert_no_anomaly_info(payload: dict) -> None:
    """校验送入推理的输入里不含任何标签/mask 等异常信息。"""
    for k in payload:
        if k.lower() in FORBIDDEN_INFER_KEYS:
            raise ComplianceViolation(
                f"推理输入包含字段 `{k}` → 违反约束5（禁止使用测试阶段的异常信息）"
            )


def assert_image_only_paths(paths: Iterable[str]) -> None:
    """校验推理读到的图片路径不来自 ground_truth 目录。"""
    for p in paths:
        parts = {x.lower() for x in str(p).replace("\\", "/").split("/")}
        if parts & FORBIDDEN_PATH_PARTS:
            raise ComplianceViolation(
                f"推理读取了标注目录下的文件（{p}）→ 违反约束5"
            )


def assert_no_filename_logic(filenames: list[str]) -> None:
    """提示性检查：文件名中若出现 NG/缺陷类关键词，说明可能按文件名作弊。"""
    suspicious = [f for f in filenames if any(k in f.lower() for k in ("ng", "bad", "defect", "anomaly"))]
    if suspicious:
        raise ComplianceViolation(
            f"文件名疑似含异常标识，禁止据此判断样本（{suspicious[:3]}）→ 违反约束5"
        )


# --------------------------------------------------------------------------
# 随机性固定（对应 C：3 次跑分波动 ≤ 2%）
# --------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    import os
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # 注意：不强制 cudnn.deterministic=True，会显著拖慢训练；
    # 若平台复现波动 >2% 再打开。
