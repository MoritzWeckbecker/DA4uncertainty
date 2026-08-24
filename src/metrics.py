"""
Attribution-based uncertainty scores.

Given a vector of per-training-sample attribution scores s ∈ R^N,
compute scalar uncertainty signals:

  abs_entropy   : entropy of the normalised |s| distribution
                  → high  = many influential training points   (aleatoric signal)
                  → low   = influence concentrated or absent   (epistemic or clean)

  pos_fraction  : Σ max(s_i, 0) / Σ|s_i|  ∈ [0, 1]
                  → ~0.5 = balanced proponents & opponents     (aleatoric signal)
                  → ~1.0 = almost all proponents               (clean/confident)
                  → ~0.0 = almost all opponents                (unusual)

  mean_abs      : mean(|s_i|)
                  → low  = overall weak influence              (epistemic signal)
                  → high = training points matter              (not epistemic)

Scale-free concentration metrics (all invariant to a global rescaling of s,
so immune to the ||g(x)||-driven confound documented for mean_abs):

  participation_ratio : (Σ|s_i|)² / Σ s_i²    ∈ [1, N]
                  → effective number of training points carrying the mass
                  → low  = a few points dominate (sparse-support signature)
                  → high = mass spread across many points

  topk_concentration(k) : Σ_{top-k} |s_i| / Σ|s_i|   ∈ [k/N, 1]
                  → fraction of total |attribution| mass in the k largest
                    contributors; the direct, scale-free test of the
                    "sparse support" hypothesis

  mean_abs_normalized  : mean(|s_i|) / ||s||_2
                  → the scale-free analogue of mean_abs (self-normalized by
                    the vector's own L2 norm instead of a raw magnitude);
                    reported alongside raw mean_abs as an honest check of
                    whether mean_abs's signal survives once the ||g(x)||-scale
                    confound is divided out
"""

import torch
import numpy as np


def abs_entropy(scores: torch.Tensor, eps: float = 1e-10) -> float:
    """Entropy of the normalised absolute-value attribution distribution."""
    abs_s = scores.abs()
    total = abs_s.sum()
    if total < eps:
        return 0.0
    p = abs_s / total
    return float(-(p * (p + eps).log()).sum())


def pos_fraction(scores: torch.Tensor, eps: float = 1e-10) -> float:
    """Fraction of total absolute attribution mass that is positive."""
    pos = scores.clamp(min=0).sum()
    total = scores.abs().sum()
    if total < eps:
        return 0.5   # undefined → neutral
    return float(pos / total)


def mean_abs(scores: torch.Tensor) -> float:
    return float(scores.abs().mean())


def mean_signed(scores: torch.Tensor) -> float:
    """Mean of the raw (signed) attribution values."""
    return float(scores.mean())


def var_attribution(scores: torch.Tensor) -> float:
    """Variance of the raw (signed) attribution values."""
    return float(scores.var())


def participation_ratio(scores: torch.Tensor, eps: float = 1e-10) -> float:
    """Effective number of contributors: (Σ|s_i|)² / Σs_i², scale-free, ∈ [1, N]."""
    abs_s = scores.abs()
    num = abs_s.sum() ** 2
    den = (scores ** 2).sum()
    if den < eps:
        return float(len(scores))
    return float(num / den)


def topk_concentration(scores: torch.Tensor, k: int, eps: float = 1e-10) -> float:
    """Fraction of total |attribution| mass carried by the k largest |s_i|."""
    abs_s = scores.abs()
    total = abs_s.sum()
    if total < eps:
        return float(k) / len(scores)
    topk_sum = torch.topk(abs_s, k=min(k, len(scores))).values.sum()
    return float(topk_sum / total)


def mean_abs_normalized(scores: torch.Tensor, eps: float = 1e-10) -> float:
    """Scale-free analogue of mean_abs: mean(|s_i|) / ||s||_2."""
    norm = scores.norm()
    if norm < eps:
        return 0.0
    return float(scores.abs().mean() / norm)


def compute_all(scores: torch.Tensor, topk: tuple = (10, 100)) -> dict:
    out = {
        "abs_entropy":          abs_entropy(scores),
        "pos_fraction":         pos_fraction(scores),
        "mean_abs":             mean_abs(scores),
        "mean_signed":          mean_signed(scores),
        "var_attribution":      var_attribution(scores),
        "participation_ratio":  participation_ratio(scores),
        "mean_abs_normalized":  mean_abs_normalized(scores),
    }
    for k in topk:
        if k < len(scores):
            out[f"top{k}_concentration"] = topk_concentration(scores, k)
    return out
