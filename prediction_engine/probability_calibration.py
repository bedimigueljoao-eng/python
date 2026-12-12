"""
Probability calibration, scoring rules (Log Loss, Brier Score, ECE),
confidence intervals, and baseline comparisons.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .data_processor import OUTCOMES, OUTCOME_TO_IDX, THEORETICAL_PROBS, normalize_probs


def wilson_confidence_interval(hits: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = hits / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)
    ) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def multiclass_log_loss(probs_list: Sequence[Dict[str, float]], actuals: Sequence[str]) -> float:
    """Compute multi-class cross-entropy (Log Loss)."""
    if not probs_list or not actuals:
        return 0.0
    eps = 1e-12
    losses = []
    for probs, actual in zip(probs_list, actuals):
        p = max(min(float(probs.get(actual, eps)), 1.0 - eps), eps)
        losses.append(-math.log(p))
    return float(np.mean(losses))


def multiclass_brier_score(probs_list: Sequence[Dict[str, float]], actuals: Sequence[str]) -> float:
    """Compute multi-class Brier score: mean sum_k (p_k - y_k)^2 (lower is better, range [0, 2])."""
    if not probs_list or not actuals:
        return 0.0
    scores = []
    for probs, actual in zip(probs_list, actuals):
        sq = sum(
            (float(probs.get(k, 0.0)) - (1.0 if k == actual else 0.0)) ** 2
            for k in OUTCOMES
        )
        scores.append(sq)
    return float(np.mean(scores))


def expected_calibration_error(
    probs_list: Sequence[Dict[str, float]], actuals: Sequence[str], n_bins: int = 5
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Compute top-label Expected Calibration Error (ECE) and reliability bins.
    """
    if not probs_list or not actuals:
        return 0.0, []

    confidences = []
    correctness = []
    for probs, actual in zip(probs_list, actuals):
        best_cat = max(OUTCOMES, key=lambda k: probs.get(k, 0.0))
        confidences.append(float(probs.get(best_cat, 0.0)))
        correctness.append(1.0 if best_cat == actual else 0.0)

    conf_arr = np.array(confidences, dtype=np.float64)
    corr_arr = np.array(correctness, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins_info: List[Dict[str, Any]] = []
    total = len(conf_arr)
    for b in range(n_bins):
        low, high = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (conf_arr >= low) & (conf_arr <= high)
        else:
            mask = (conf_arr >= low) & (conf_arr < high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf_arr[mask]))
            avg_acc = float(np.mean(corr_arr[mask]))
            ece += (count / total) * abs(avg_acc - avg_conf)
            bins_info.append(
                {
                    "bin_range": f"{low:.2f}-{high:.2f}",
                    "count": count,
                    "avg_confidence": round(avg_conf, 4),
                    "empirical_accuracy": round(avg_acc, 4),
                }
            )
    return float(ece), bins_info


def shrink_to_theoretical_prior(
    empirical_probs: Dict[str, float],
    sample_size: int,
    prior_strength: float = 30.0,
) -> Dict[str, float]:
    """
    Bayesian Dirichlet shrinkage toward the exact Bac Bo theoretical distribution.
    With small sample_size, predictions remain conservative near theoretical priors;
    with larger empirical evidence, data carries greater weight.
    """
    n = max(float(sample_size), 0.0)
    weight_data = n / (n + prior_strength) if (n + prior_strength) > 0 else 0.0
    blended = {
        k: weight_data * float(empirical_probs.get(k, THEORETICAL_PROBS[k]))
        + (1.0 - weight_data) * THEORETICAL_PROBS[k]
        for k in OUTCOMES
    }
    return normalize_probs(blended)


def temperature_calibrate(probs: Dict[str, float], temperature: float = 1.15) -> Dict[str, float]:
    """Apply temperature scaling in log-probability space to avoid overconfident extremes."""
    t = max(float(temperature), 0.1)
    logits = {k: math.log(max(float(probs.get(k, 1e-6)), 1e-6)) / t for k in OUTCOMES}
    max_l = max(logits.values())
    exps = {k: math.exp(logits[k] - max_l) for k in OUTCOMES}
    return normalize_probs(exps)


def theoretical_baseline_metrics(actuals: Sequence[str]) -> Dict[str, float]:
    """Evaluate the mathematical Bac Bo theoretical baseline on `actuals`."""
    if not actuals:
        return {"hit_rate": 0.0, "log_loss": 0.0, "brier_score": 0.0}
    probs_list = [dict(THEORETICAL_PROBS) for _ in actuals]
    # Theoretical baseline predicts Player or Banker (44.37% each)
    hits = sum(1 for a in actuals if a == "P")
    return {
        "hit_rate": round((hits / len(actuals)) * 100.0, 2),
        "log_loss": round(multiclass_log_loss(probs_list, actuals), 4),
        "brier_score": round(multiclass_brier_score(probs_list, actuals), 4),
    }


def confidence_label_from_score(score: float, sufficient: bool) -> str:
    if not sufficient:
        return "Insuficiente"
    if score >= 0.72:
        return "Elevada"
    if score >= 0.48:
        return "Moderada"
    return "Baixa"
