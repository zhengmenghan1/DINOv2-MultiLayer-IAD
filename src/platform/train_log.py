"""按训练平台规范写入 state.txt。

进度行包含 Epoch(train)、Iter、lr、eta、time、memory 和 loss 字段，
正常结束时写入 finish。冻结主干建库时 lr 为 0；loss 为调用方传入
的统计值，docker/train.py 使用当前图像 patch 特征的平均 L2 范数，
不表示优化损失。memory 记录 GPU 峰值显存，单位为 MB。
"""

from __future__ import annotations

import time
from pathlib import Path


class TrainStateLog:
    """state.txt 写入器。用法::

        with TrainStateLog("/output_dir/state.txt") as log:
            for batch in log.iter(epochs=1, batches=59):
                ...  # 处理第 batch 张图
                log.emit(loss=avg_dist)      # 每个批处理完调用一次
            log.finish()
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8")
        self._t0 = time.perf_counter()
        self._last = self._t0
        self._epoch_batches = 1
        self._batch_idx = 0
        self._total_batches = 1
        self._peak_mb = 0.0
        self._finished = False

    # ------------------------------------------------------------------ #
    def __enter__(self) -> "TrainStateLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    # ------------------------------------------------------------------ #
    def iter(self, epochs: int, batches: int):
        """声明 epochs×batches 的进度骨架；yield (epoch, batch_idx)。"""
        self._total_batches = max(1, batches)
        for ep in range(1, epochs + 1):
            self._batch_idx = 0
            for b in range(1, batches + 1):
                self._batch_idx = b
                yield ep, b

    def _peak_gpu_mb(self) -> int:
        try:
            import torch

            if torch.cuda.is_available():
                self._peak_mb = max(
                    self._peak_mb, torch.cuda.max_memory_allocated() / 1024**2)
        except Exception:
            pass
        return int(self._peak_mb)

    def emit(self, loss: float, lr: float = 0.0, epoch: int = 1,
             dt: float | None = None) -> None:
        """输出一行标准格式的进度。dt=当前迭代耗时（None 则自动按上次 emit 间隔）。"""
        now = time.perf_counter()
        step_t = dt if dt is not None else now - self._last
        self._last = now
        eta = max(0.0, (now - self._t0)
                  / max(1, self._batch_idx)
                  * (self._total_batches - self._batch_idx))
        hh, rem = divmod(int(eta), 3600)
        mm, ss = divmod(rem, 60)
        line = (f"Epoch(train) [{epoch}][{self._batch_idx}/{self._total_batches}] "
                f"Iter: {self._batch_idx * 10}/{self._total_batches * 10} "
                f"lr:{lr:.6f}  eta:{hh}:{mm:02d}:{ss:02d}  "   # 与规范样例一致：0:00:08
                f"time:{step_t:.6f}  "
                f"memory:{self._peak_gpu_mb()}  loss:{loss:.6f}")
        self._f.write(line + "\n")
        self._f.flush()

    def finish(self) -> None:
        """任务结束调用（结束后 state.txt 末行应为 finish）。"""
        if self._finished:
            return
        self._f.write("finish\n")
        self._f.flush()
        self._finished = True
