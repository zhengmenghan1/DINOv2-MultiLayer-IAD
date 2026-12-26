"""Train-only diagonal patch distributions; frozen one-forward localization gate.

Inspired by PaDiM, not a full-covariance PaDiM implementation. No test images or
labels are accepted by the fitting API. The bank/backbone remain unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

VERSION = 2


def split_normal_paths(paths):
    """Deterministic 80/20 split for fitting and normal-only calibration."""
    paths = sorted(paths)
    if len(paths) < 6:
        raise ValueError("normalstats requires at least 6 normal training images")
    order = torch.randperm(len(paths), generator=torch.Generator().manual_seed(30)).tolist()
    n = max(2, min(32, len(paths) // 5))
    return [paths[i] for i in order[n:]], [paths[i] for i in order[:n]]


def fit_moments(total, total_sq, n):
    if n < 2:
        raise ValueError("at least two fitting normals are required")
    mean = total / n
    var = ((total_sq - total.square() / n) / (n - 1)).clamp_min(0)
    # Shrink the diagonal variance toward a channel-wise spatial prior. This
    # avoids huge responses to almost-constant dimensions / small sample sizes.
    prior = var.flatten(0, 1).median(dim=0).values.clamp_min(1e-6)
    shrink = min(.5, max(.1, 2.0 / n))
    var = (1.0 - shrink) * var + shrink * prior
    return mean.float(), var.clamp_min(1e-6).float()


@torch.inference_mode()
def local_deviation(selected, mean, var):
    """Minimum diagonal standardized residual over +/- one patch position.

    Tolerates small normal translations; no wraparound at image boundaries.
    All arithmetic is FP32 and uses the existing backbone features.
    """
    h, w, _ = mean.shape
    if selected.shape != mean.shape or var.shape != mean.shape:
        raise ValueError("normalstats feature grid shape mismatch")
    mp = F.pad(mean.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0]
    vp = F.pad(var.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0]
    best = torch.full((h, w), float("inf"), device=selected.device)
    for y in range(3):
        for x in range(3):
            m = mp[:, y:y+h, x:x+w].permute(1, 2, 0)
            v = vp[:, y:y+h, x:x+w].permute(1, 2, 0)
            score = ((selected.float() - m).square() / v).mean(dim=-1)
            best = torch.minimum(best, score)
    return best.sqrt()


class NormalStats:
    def __init__(self, payload, device, bank_meta, feature_dim):
        meta = payload["meta"]
        if meta.get("normalstats_version") != VERSION:
            raise ValueError("unsupported normalstats version")
        for key in ("category", "backbone", "layers", "image_size", "resize_mode"):
            if meta.get(key) != bank_meta.get(key):
                raise ValueError(f"normalstats {key} does not match base bank")
        if meta.get("train_source") != "train/good" or int(meta["feature_dim"]) != feature_dim:
            raise ValueError("invalid normalstats training source or feature dimension")
        self.indices = payload["indices"].to(device=device, dtype=torch.long)
        self.mean = payload["mean"].to(device=device, dtype=torch.float32)
        self.var = payload["var"].to(device=device, dtype=torch.float32)
        self.reference = payload["reference"].to(device=device, dtype=torch.float32)
        if (self.mean.ndim != 3 or self.var.shape != self.mean.shape
                or self.reference.shape != self.mean.shape[:2]
                or self.indices.ndim != 1 or len(self.indices) != self.mean.shape[-1]
                or self.indices.min() < 0 or self.indices.max() >= feature_dim):
            raise ValueError("invalid normalstats tensor shapes")
        for t in (self.mean, self.var, self.reference):
            if not torch.isfinite(t).all():
                raise ValueError("nonfinite normalstats tensor")
            t.requires_grad_(False)
        if (self.var <= 0).any() or (self.reference <= 0).any():
            raise ValueError("normalstats variance/reference must be positive")

    @torch.inference_mode()
    def adjust(self, q, distances, hw, strength):
        if not 0 <= strength <= .5:
            raise ValueError("normalstats strength must be in [0,.5]")
        if tuple(hw) != tuple(self.mean.shape[:2]):
            raise ValueError("normalstats requires the same feature grid used in training")
        if strength == 0:
            return distances
        selected = q[:, self.indices].reshape(*hw, -1)
        deviation = local_deviation(selected, self.mean, self.var)
        ratio = (deviation / self.reference).clamp_min(1e-6)
        # Bounded gate: retain bank evidence, avoid replacing the map with a
        # potentially misaligned position model. No per-test-image fitting.
        gate = 1 + strength * torch.tanh(ratio.log())
        return distances * gate.flatten()
