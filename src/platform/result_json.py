"""平台推理侧接口适配：结果 JSON 和 reasoning.log。

依据《AI训练平台第三方推理库集成规范》：
- 每张图一个独立 JSON，输出到容器内 `/output/`，命名 `图片名.json`
- 无缺陷的图也必须生成文件，内容为空数组 `[]`（漏了会导致平台判分异常）
- 无监督分割（algorithmType=103）示例：

    [{ "category_Name": "1", "score": 0.9691603, "id": 1,
       "segmentation": [[1019.0,247.0,1177.0,247.0,1244.0,262.0]],
       "type": "polygon" }]

  文档写明「`score` 无监督分割不填」，所以正常情况不写 score 字段。
- 日志写 `/output/reasoning.log`：
    开始  `reasoning start`
    进度  `reasoning imageName=xxx.bmp,sequence=1,algRunTime=153.8,sdkRunTime=2748.1`
    错误  `reasoning error, code=0x80100000, message=...`
    成功  `reasoning close success`
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_payload(polygons: list[list[float]],
                  category_name: str = "1",
                  with_score: bool = False,
                  score: float | None = None,
                  geom_type: str = "polygon") -> list[dict]:
    """多边形列表 → 平台结果结构。无缺陷时返回 `[]`。"""
    if not polygons:
        return []
    if geom_type not in ("polygon", "rect"):
        raise ValueError(f"type 只能是 polygon / rect，收到 {geom_type}")
    out = []
    for i, seg in enumerate(polygons, start=1):
        item: dict = {"category_Name": category_name}
        if with_score and score is not None:
            item["score"] = float(score)
        item["id"] = i
        item["segmentation"] = [seg]
        item["type"] = geom_type
        out.append(item)
    return out


def write_result_json(out_dir: str | Path,
                      image_name: str,
                      polygons: list[list[float]],
                      category_name: str = "1",
                      with_score: bool = False,
                      score: float | None = None,
                      geom_type: str = "polygon") -> Path:
    """保存单张图的结果 JSON，无缺陷时写入空数组。

    image_name 可含子目录，例如 叠片/090.png 对应 叠片/090.json，
    以保留相对路径并避免不同子目录的同名文件互相覆盖。
    """
    d = Path(out_dir)
    p = (d / Path(image_name)).with_suffix(".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = build_payload(polygons, category_name=category_name,
                            with_score=with_score, score=score,
                            geom_type=geom_type)
    # 无缺陷 → 空数组，必须是合法 JSON（不是空文件）
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


class ReasoningLog:
    """`/output/reasoning.log` 写入器。失败时也要写 `reasoning error`。"""

    def __init__(self, out_dir: str | Path):
        self.path = Path(out_dir) / "reasoning.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self._closed = False
        # 未显式关闭日志时，由 atexit 尝试写入 failed 结束标记。
        # 该回调不能覆盖 os._exit 等直接终止进程的情况。
        import atexit
        atexit.register(self._atexit_close)

    def _atexit_close(self) -> None:
        if not self._closed:
            try:
                self.close(False)
            except Exception:                                # noqa: BLE001
                pass

    def start(self) -> None:
        self._line("reasoning start")

    def item(self, image_name: str, sequence: int,
             alg_run_time: float, sdk_run_time: float) -> None:
        self._line(f"reasoning imageName={image_name},sequence={sequence},"
                   f"algRunTime={alg_run_time:.1f},sdkRunTime={sdk_run_time:.1f}")

    def error(self, code: str, message: str) -> None:
        # close() 之后仍要能记 error（如 pred.json finalize 失败）：
        # 文件已关就重新以追加方式打开，保证错误一定留痕、可排查。
        if self._closed:
            try:
                self._f = open(self.path, "a", encoding="utf-8")
                self._closed = False
            except Exception:                                # noqa: BLE001
                return
        self._line(f"reasoning error, code={code}, message={message}")
        try:
            self._f.flush()
        except Exception:                                    # noqa: BLE001
            pass

    def close(self, success: bool = True) -> None:
        # 任务异常时可能在 close 之后再次记录错误；这里保持关闭操作幂等。
        if self._closed:
            return
        # 顺序不可颠倒：先写结束行，再置 _closed。
        # `_line()` 开头有 `if self._closed: return`，若先置位则结束行被吞掉，
        # 平台根据结束标记判断日志是否完整，因此必须先写结束行再关闭文件。
        self._line("reasoning close success" if success
                   else "reasoning close failed")
        self._closed = True
        try:
            self._f.close()
        except Exception:                                    # noqa: BLE001
            pass

    def _line(self, s: str) -> None:
        if self._closed:
            return
        self._f.write(s + "\n")
        self._f.flush()

    def __enter__(self) -> "ReasoningLog":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close(success=exc[0] is None)
        self._f.close()


# ---------------------------------------------------------------------------
# 分数图后处理：center-surround 锐化与图像级分数聚合。
# ---------------------------------------------------------------------------
def _agg_topk_mean(a: np.ndarray, k: int) -> float:
    """top-k 像素均值（np.partition，O(n)，与 exp_postprocess.agg_topk_mean 一致）。"""
    f = a.ravel()
    if k >= f.size:
        return float(f.mean())
    part = np.partition(f, f.size - k)[-k:]
    return float(part.mean())


def _agg_quantile(a: np.ndarray, q: float) -> float:
    return float(np.quantile(a, q))


# 键名与 exp_postprocess.py::IMAGE_AGGS 一致（per_class.yaml 的 image_agg 直接引用）
IMAGE_AGGS = {
    "top5": lambda a: _agg_topk_mean(a, 5),
    "top10": lambda a: _agg_topk_mean(a, 10),
    "top50": lambda a: _agg_topk_mean(a, 50),
    "top1%": lambda a: _agg_topk_mean(a, max(1, int(a.size * 0.01))),
    "top5%": lambda a: _agg_topk_mean(a, max(1, int(a.size * 0.05))),
    "q99.9": lambda a: _agg_quantile(a, 0.999),
    "q99": lambda a: _agg_quantile(a, 0.99),
    "q95": lambda a: _agg_quantile(a, 0.95),
    "mean": lambda a: float(a.mean()),
}


def cs_sharpen(arr: np.ndarray, sigma: float, lam: float) -> np.ndarray:
    """对原图尺寸的归一化分数图进行 center-surround 锐化。

    sigma 定义在长边 512 的网格上，处理公式为：
        clip(x - lam * up512(G_sigma(down512(x))), 0)
    高斯核半径为 int(4*sigma+0.5)，边界使用 BORDER_REFLECT。
    返回新数组，不修改输入。
    """
    import cv2                                                  # 局部导入：写线程才用
    x = np.ascontiguousarray(arr, dtype=np.float32)
    h, w = x.shape
    th, tw = ((512, int(round(w * 512 / h))) if h >= w
              else (int(round(h * 512 / w)), 512))
    small = cv2.resize(x, (tw, th), interpolation=cv2.INTER_LINEAR)
    radius = int(4.0 * float(sigma) + 0.5)
    k = 2 * radius + 1
    b = cv2.GaussianBlur(small, (k, k), sigmaX=float(sigma),
                         sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT)
    up = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    # x − λ·surround 融合为一次遍历（addWeighted），负值归零再用 THRESH_TOZERO
    out = cv2.addWeighted(x, 1.0, up, -float(lam), 0.0)
    cv2.threshold(out, 0.0, 0.0, cv2.THRESH_TOZERO, dst=out)
    return out


def upk_peak(arr: np.ndarray, k: int, blend: float) -> np.ndarray:
    """对原图尺寸分数图进行峰值保持上采样，返回新数组。

    先缩放到长边 512，按 k×k 分块取最大值并以最近邻插值还原网格，
    再与原网格按 blend 混合，最后插值回输入尺寸。分块不足处以零填充。
    """
    import cv2                                                  # 局部导入：写线程才用
    x = np.ascontiguousarray(arr, dtype=np.float32)
    h, w = x.shape
    th, tw = ((512, int(round(w * 512 / h))) if h >= w
              else (int(round(h * 512 / w)), 512))
    small = cv2.resize(x, (tw, th), interpolation=cv2.INTER_LINEAR)
    k = int(k)
    H8, W8 = -(-th // k), -(-tw // k)
    padded = cv2.copyMakeBorder(small, 0, H8 * k - th, 0, W8 * k - tw,
                                cv2.BORDER_CONSTANT, value=0.0)
    peak_small = padded.reshape(H8, k, W8, k).max(axis=(1, 3))      # (H8, W8)
    peak = cv2.resize(peak_small, (tw, th), interpolation=cv2.INTER_NEAREST)
    m512 = cv2.addWeighted(peak, float(blend), small, 1.0 - float(blend), 0.0)
    np.clip(m512, 0.0, 1.0, out=m512)
    return cv2.resize(m512, (w, h), interpolation=cv2.INTER_LINEAR)


def cs_sharpen_512(arr: np.ndarray, sigma: float, lam: float) -> np.ndarray:
    """对已处于评测目标尺寸的分数图执行 center-surround 锐化。

    直接计算 clip(x - lam*G_sigma(x), 0)，不再进行尺寸转换。
    返回新数组，不修改输入。
    """
    import cv2
    x = np.ascontiguousarray(arr, dtype=np.float32)
    radius = int(4.0 * float(sigma) + 0.5)
    k = 2 * radius + 1
    b = cv2.GaussianBlur(x, (k, k), sigmaX=float(sigma),
                         sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT)
    out = cv2.addWeighted(x, 1.0, b, -float(lam), 0.0)
    cv2.threshold(out, 0.0, 0.0, cv2.THRESH_TOZERO, dst=out)
    return out


def upk_peak_512(arr: np.ndarray, k: int, blend: float) -> np.ndarray:
    """在评测目标尺寸上执行分块最大值、最近邻插值和加权融合。

    不再转换输出尺寸，返回新数组，不修改输入。
    """
    import cv2
    x = np.ascontiguousarray(arr, dtype=np.float32)
    th, tw = x.shape
    k = int(k)
    H8, W8 = -(-th // k), -(-tw // k)
    padded = cv2.copyMakeBorder(x, 0, H8 * k - th, 0, W8 * k - tw,
                                cv2.BORDER_CONSTANT, value=0.0)
    peak = cv2.resize(padded.reshape(H8, k, W8, k).max(axis=(1, 3)),
                      (tw, th), interpolation=cv2.INTER_NEAREST)
    m = cv2.addWeighted(peak, float(blend), x, 1.0 - float(blend), 0.0)
    np.clip(m, 0.0, 1.0, out=m)
    return m


class PredWriter:
    """保存平台指标计算所需的 npy 分数图和 pred.json。

    pixel_post 从逐类配置读取，仅作用于归一化后的像素分数图。
    图像级分数使用后处理前的分数图，默认取 max，也支持 image_agg 指定的聚合。
    调用方提供 image_score 且未指定聚合函数时，直接使用该分数。

    产物结构：
        <pred-path>/pred.json
        <pred-path>/pred_maps/test/<stem>.npy
    pred.json 使用 test/<image_name> 作为键，并记录分数图相对于 pred-path 的路径。
    """

    def __init__(self, pred_dir: str | Path, enabled: bool = True):
        self.dir = Path(pred_dir)
        self.enabled = bool(enabled)
        self.maps_dir = self.dir / "pred_maps" / "test"
        self.entries: dict[str, dict] = {}

    @staticmethod
    def normalize(score_map, threshold: float | None,
                  min_score: float = 0.5) -> np.ndarray:
        """将连续分数图截断映射到 [0,1]，threshold 对应 min_score。

        min_score 读取平台 cnnParam.MinScore，默认 0.5。
        """
        thr = float(threshold) if (threshold and float(threshold) > 0) else 1.0
        ms = float(min_score) if (min_score and float(min_score) > 0) else 0.5
        # 保留除法运算顺序：min_score=0.5 时，分母为 2*threshold。
        arr = np.asarray(score_map, dtype=np.float32) / (thr / ms)
        # 除法已生成新数组，clip 可就地处理，不修改原始 score_map。
        np.clip(arr, 0.0, 1.0, out=arr)
        return arr

    def add(self, image_name: str, score_map, threshold: float | None,
            shape: tuple[int, int] | None = None,
            min_score: float = 0.5,
            pixel_post: dict | None = None,
            image_agg: str | None = None,
            native512: bool = False,
            image_score: float | None = None) -> None:
        """保存单张图的分数图，并在内存中登记 pred.json 条目。

        native512=True 表示输入已是长边 512 的目标尺寸，使用对应后处理函数；
        False 表示输入是原图尺寸，后处理在 512 网格计算再还原。
        score_map=None 时写全零占位图。shape 应由调用方提供原图 (H,W)，
        缺失或无效时写入 (1,1) 占位图，此时无法保证与原图对齐。
        """
        if not self.enabled:
            return
        # 保留 image_name 的相对目录结构，避免同名文件互相覆盖。
        rel = Path(image_name)
        stem_rel = rel.with_suffix("")
        if score_map is not None:
            # 图像级聚合使用后处理前的归一化分数图。
            arr_base = self.normalize(score_map, threshold, min_score=min_score)
            if pixel_post:
                if native512:
                    if "up_k" in pixel_post:
                        arr = upk_peak_512(arr_base, int(pixel_post["up_k"]),
                                           float(pixel_post.get("up_blend", 0.5)))
                    else:
                        arr = cs_sharpen_512(arr_base, pixel_post["cs_sigma"],
                                             pixel_post["cs_lambda"])
                elif "up_k" in pixel_post:
                    arr = upk_peak(arr_base, int(pixel_post["up_k"]),
                                   float(pixel_post.get("up_blend", 0.5)))
                else:
                    arr = cs_sharpen(arr_base, pixel_post["cs_sigma"],
                                     pixel_post["cs_lambda"])
            else:
                arr = arr_base
            fn = IMAGE_AGGS.get(str(image_agg)) if image_agg else None
            if image_score is not None and fn is None:
                # 未指定 image_agg 时，使用调用方从 patch 网格计算的图像级分数。
                score_val = float(image_score)
            else:
                score_val = float(fn(arr_base)) if fn is not None else float(arr_base.max())
        else:
            h, w = shape if shape else (0, 0)
            arr = (np.zeros((int(h), int(w)), dtype=np.float32) if h > 0 and w > 0
                   else np.zeros((1, 1), dtype=np.float32))
            score_val = 0.0
        out_path = self.maps_dir / stem_rel.with_suffix(".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, arr)
        self.entries[f"test/{rel.as_posix()}"] = {
            "anomaly_score": round(score_val, 6),
            "anomaly_map": f"pred_maps/test/{stem_rel.as_posix()}.npy",
        }

    def finalize(self) -> Path | None:
        if not self.enabled:
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / "pred.json"
        p.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        return p
