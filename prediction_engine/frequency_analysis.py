"""
Strategy 1: Historical Frequency Analysis
Strategy 2: Moving / Sliding Window Frequency Analysis (5, 10, 20, 30, 50, 100)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

from .data_processor import (
    NO_SUGGESTION,
    OUTCOMES,
    THEORETICAL_PROBS,
    StrategyResult,
    normalize_probs,
)
from .probability_calibration import (
    confidence_label_from_score,
    shrink_to_theoretical_prior,
    wilson_confidence_interval,
)

MOVING_WINDOWS = (5, 10, 20, 30, 50, 100)


def _compute_counts_and_freqs(seq: Sequence[str]) -> Dict[str, Any]:
    n = len(seq)
    counts = {k: 0 for k in OUTCOMES}
    for item in seq:
        if item in counts:
            counts[item] += 1
    rel = {k: (counts[k] / n if n > 0 else THEORETICAL_PROBS[k]) for k in OUTCOMES}
    pct = {k: round(rel[k] * 100.0, 2) for k in OUTCOMES}
    return {"n": n, "counts": counts, "relative": rel, "percent": pct}


def analyze_historical_frequency(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 1 — Frequência Histórica:
    Absolute & relative frequency, percentage distribution, comparison with recent window (last 20)
    and with theoretical Bac Bo expectation.
    """
    n = len(history)
    full_stats = _compute_counts_and_freqs(history)
    recent_slice = history[-20:] if n >= 20 else history
    recent_stats = _compute_counts_and_freqs(recent_slice)

    if n < 10:
        return StrategyResult(
            model_id="historical_frequency",
            model_name="Frequência Histórica",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Amostra insuficiente ({n} resultados; mínimo recomendado: 10).",
            historical_metrics=historical_metrics or {},
            details={
                "full_history": full_stats,
                "recent_20": recent_stats,
                "theoretical_diff_pct": {
                    k: round(full_stats["percent"][k] - THEORETICAL_PROBS[k] * 100.0, 2)
                    for k in OUTCOMES
                },
            },
        )

    # Bayesian shrinkage with Dirichlet prior strength = 40 pseudo-rounds
    calibrated_probs = shrink_to_theoretical_prior(
        full_stats["relative"], sample_size=n, prior_strength=40.0
    )

    # Divergence between full history and recent 20
    tv_distance = 0.5 * sum(
        abs(full_stats["relative"][k] - recent_stats["relative"][k]) for k in OUTCOMES
    )

    # Deviation from theoretical distribution
    theo_dev = sum(
        abs(full_stats["relative"][k] - THEORETICAL_PROBS[k]) for k in OUTCOMES
    )

    best_cat = max(OUTCOMES, key=lambda k: calibrated_probs[k])
    ci = {
        k: [round(lo * 100, 2), round(hi * 100, 2)]
        for k in OUTCOMES
        for lo, hi in [wilson_confidence_interval(full_stats["counts"][k], n)]
    }

    # Confidence rises modestly with sample size and clear empirical separation
    sorted_p = sorted(calibrated_probs.values(), reverse=True)
    margin = sorted_p[0] - sorted_p[1]
    sample_factor = min(1.0, math.log1p(n) / math.log1p(200))
    conf = min(0.85, max(0.25, 0.30 * sample_factor + min(0.45, margin * 3.5)))
    sufficient = n >= 15

    return StrategyResult(
        model_id="historical_frequency",
        model_name="Frequência Histórica",
        prediction=best_cat if sufficient else NO_SUGGESTION,
        probabilities=calibrated_probs,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient),
        sufficient_evidence=sufficient,
        justification=(
            f"Distribuição acumulada em {n} rondas: P={full_stats['percent']['P']}%, "
            f"B={full_stats['percent']['B']}%, T={full_stats['percent']['T']}%. "
            f"Divergência recente (últimas {len(recent_slice)}): {tv_distance * 100:.1f} pp."
        ),
        historical_metrics=historical_metrics or {},
        details={
            "full_history": full_stats,
            "recent_20": recent_stats,
            "tv_distance_recent_vs_full": round(tv_distance, 4),
            "theoretical_deviation": round(theo_dev, 4),
            "theoretical_diff_pct": {
                k: round(full_stats["percent"][k] - THEORETICAL_PROBS[k] * 100.0, 2)
                for k in OUTCOMES
            },
            "confidence_intervals_95": ci,
        },
    )


def analyze_moving_frequency(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 2 — Frequência Móvel:
    Analyzes windows of 5, 10, 20, 30, 50, 100 outcomes, detects recent regime shifts
    against the full history, and blends multi-scale window signals.
    """
    n = len(history)
    full_stats = _compute_counts_and_freqs(history)
    windows_report: Dict[str, Any] = {}

    # Window weights emphasize medium/stable windows (20, 30, 50) over noisy 5-round fluctuations
    base_weights = {5: 0.08, 10: 0.16, 20: 0.28, 30: 0.22, 50: 0.16, 100: 0.10}
    blended = {k: 0.0 for k in OUTCOMES}
    total_w = 0.0

    for w in MOVING_WINDOWS:
        effective_slice = history[-w:] if n > 0 else []
        eff_n = len(effective_slice)
        w_stats = _compute_counts_and_freqs(effective_slice)
        deltas = {
            k: round((w_stats["relative"][k] - full_stats["relative"][k]) * 100.0, 2)
            for k in OUTCOMES
        }
        # Z-score of recent window vs full history proportion
        z_scores: Dict[str, float] = {}
        for k in OUTCOMES:
            p0 = min(max(full_stats["relative"][k], 0.02), 0.98)
            se = math.sqrt(p0 * (1.0 - p0) / max(eff_n, 1))
            z_scores[k] = round((w_stats["relative"][k] - p0) / se, 2) if eff_n > 0 else 0.0

        windows_report[f"last_{w}"] = {
            "window": w,
            "actual_samples": eff_n,
            "counts": w_stats["counts"],
            "percent": w_stats["percent"],
            "delta_vs_full_pp": deltas,
            "z_scores": z_scores,
        }

        if eff_n >= min(w, 5):
            # Shrink noisy small windows stronger toward theoretical prior
            shrunk = shrink_to_theoretical_prior(
                w_stats["relative"], sample_size=eff_n, prior_strength=22.0
            )
            coverage = eff_n / w
            w_eff = base_weights[w] * (0.5 + 0.5 * coverage)
            for k in OUTCOMES:
                blended[k] += w_eff * shrunk[k]
            total_w += w_eff

    if n < 10 or total_w <= 0:
        return StrategyResult(
            model_id="moving_frequency",
            model_name="Frequência Móvel",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Dados insuficientes para janelas móveis ({n} resultados; mínimo: 10).",
            historical_metrics=historical_metrics or {},
            details={"windows": windows_report, "shift_detected": False},
        )

    raw_probs = {k: blended[k] / total_w for k in OUTCOMES}
    probs = normalize_probs(raw_probs)

    # Detect notable shift in last 20 vs full history (|z| >= 1.96)
    z20 = windows_report["last_20"]["z_scores"]
    max_abs_z = max(abs(z20[k]) for k in OUTCOMES)
    shift_detected = n >= 30 and max_abs_z >= 1.96
    shift_cat = max(OUTCOMES, key=lambda k: abs(z20[k]))

    best_cat = max(OUTCOMES, key=lambda k: probs[k])
    sorted_p = sorted(probs.values(), reverse=True)
    margin = sorted_p[0] - sorted_p[1]
    conf = min(0.82, max(0.24, 0.30 + min(0.35, margin * 3.0) + (0.10 if shift_detected else 0.0)))
    sufficient = n >= 15

    shift_msg = (
        f"Alteração recente detetada em {shift_cat} (z={z20[shift_cat]:+.2f} nos últimos 20)."
        if shift_detected
        else "Sem desvio estatístico acentuado nas janelas móveis face ao histórico."
    )

    return StrategyResult(
        model_id="moving_frequency",
        model_name="Frequência Móvel",
        prediction=best_cat if sufficient else NO_SUGGESTION,
        probabilities=probs,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient),
        sufficient_evidence=sufficient,
        justification=f"Combinação multi-janela (5/10/20/30/50/100). {shift_msg}",
        historical_metrics=historical_metrics or {},
        details={
            "windows": windows_report,
            "shift_detected": shift_detected,
            "max_z_last_20": round(max_abs_z, 2),
        },
    )
