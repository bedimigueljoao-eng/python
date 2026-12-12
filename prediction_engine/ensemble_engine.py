"""
Strategy 8: Adaptive Model + Calibrated Multi-Strategy Ensemble Engine
- Combines probabilities via calibrated performance-weighted Bayesian/Log pool (not simple voting)
- Smoothly adapts weights based on validated Log Loss / Brier Score & recent vs cumulative trends
- Detects performance degradation and preserves a theoretical reference model
- Computes strategy consensus, divergence (JSD), and abstains ("SEM SUGESTÃO CONFIÁVEL")
  when statistical evidence is insufficient or strategies strongly diverge.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    temperature_calibrate,
)

# Default prior weights across strategies
DEFAULT_STRATEGY_WEIGHTS: Dict[str, float] = {
    "historical_frequency": 1.0,
    "moving_frequency": 1.15,
    "sequence_analysis": 1.0,
    "markov_chain": 1.2,
    "pattern_transition": 0.95,
    "statistical_tests": 1.1,
    "logistic_regression": 1.15,
    "random_forest": 1.15,
    "gradient_boosting": 1.15,
    "stat_feature_classifier": 0.95,
    "ml_ensemble": 1.1,
}

MIN_EVALUATED_FOR_ADAPTATION = 15
MIN_VALIDATED_SAMPLE = 20


def _jensen_shannon_divergence(probs_list: Sequence[Dict[str, float]]) -> float:
    """Compute multi-distribution Jensen-Shannon divergence in [0, 1] (base e / ln(K))."""
    if len(probs_list) < 2:
        return 0.0
    m = {
        k: sum(float(p[k]) for p in probs_list) / len(probs_list)
        for k in OUTCOMES
    }
    ent_m = -sum(m[k] * math.log(max(m[k], 1e-12)) for k in OUTCOMES)
    avg_ent = sum(
        -sum(float(p[k]) * math.log(max(float(p[k]), 1e-12)) for k in OUTCOMES)
        for p in probs_list
    ) / len(probs_list)
    jsd = max(0.0, ent_m - avg_ent)
    return min(1.0, jsd / math.log(len(OUTCOMES)))


def update_adaptive_weights(
    strategy_metrics: Dict[str, Dict[str, Any]],
    previous_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Strategy 8 — Modelo Adaptativo:
    Evaluates cumulative vs recent (last 20) strategy performance, detects degradation,
    and smoothly updates ensemble weights ONLY when sample size >= MIN_EVALUATED_FOR_ADAPTATION
    to avoid abrupt reactions to 2-3 noisy outcomes.
    """
    prev = dict(previous_weights or DEFAULT_STRATEGY_WEIGHTS)
    new_weights: Dict[str, float] = {}
    diagnostics: Dict[str, Any] = {}

    # Theoretical baseline Log Loss on Bac Bo
    theo_ref_ll = -sum(
        THEORETICAL_PROBS[k] * math.log(THEORETICAL_PROBS[k]) for k in OUTCOMES
    )  # ~ 0.973

    for sid, base_w in DEFAULT_STRATEGY_WEIGHTS.items():
        m = strategy_metrics.get(sid, {})
        eval_n = int(m.get("evaluated_predictions", 0))
        cum_hr = float(m.get("hit_rate", 0.0))
        rec_n = int(m.get("recent_20_evaluated", 0))
        rec_hr = float(m.get("recent_20_hit_rate", 0.0))
        ll = m.get("log_loss")

        prev_w = float(prev.get(sid, base_w))
        degradation = False
        reason = "Amostra insuficiente para adaptação; peso mantido estável."

        if eval_n >= MIN_EVALUATED_FOR_ADAPTATION and ll is not None:
            # Smooth target weight based on inverse Log Loss relative to theoretical entropy
            skill_ratio = max(0.45, min(1.65, theo_ref_ll / max(float(ll), 0.35)))
            target_w = base_w * skill_ratio

            # Detect degradation if recent 20 dropped >= 10 pp below cumulative (with >= 10 recent)
            if rec_n >= 10 and (cum_hr - rec_hr) >= 10.0:
                degradation = True
                target_w *= 0.80
                reason = (
                    f"Degradação recente detetada (recente {rec_hr:.1f}% vs acumulado {cum_hr:.1f}%). "
                    "Peso reduzido gradualmente."
                )
            else:
                reason = (
                    f"Adaptação gradual ativa ({eval_n} avaliadas, Log Loss={ll}, acerto={cum_hr:.1f}%)."
                )

            # Smooth exponential moving update (alpha=0.20) to prevent sudden shifts
            alpha = 0.20 * min(1.0, eval_n / 40.0)
            updated = (1.0 - alpha) * prev_w + alpha * target_w
        else:
            updated = prev_w

        updated = max(0.35, min(2.0, updated))
        new_weights[sid] = round(updated, 4)
        diagnostics[sid] = {
            "weight": new_weights[sid],
            "previous_weight": round(prev_w, 4),
            "evaluated": eval_n,
            "degradation_detected": degradation,
            "note": reason,
        }

    # Normalize mean weight to 1.0 for readability
    mean_w = sum(new_weights.values()) / max(len(new_weights), 1)
    if mean_w > 0:
        new_weights = {k: round(v / mean_w, 4) for k, v in new_weights.items()}
        for sid in diagnostics:
            diagnostics[sid]["weight"] = new_weights[sid]

    return {
        "weights": new_weights,
        "diagnostics": diagnostics,
        "reference_theoretical_entropy": round(theo_ref_ll, 4),
    }


def combine_ensemble(
    strategy_results: List[StrategyResult],
    strategy_metrics: Dict[str, Dict[str, Any]],
    adaptive_state: Dict[str, Any],
    total_rounds: int,
) -> Dict[str, Any]:
    """
    Combine independent strategy outputs into a calibrated Ensemble decision.
    Uses weighted probability pooling (linear + log-opinion pool) shrunk toward
    the theoretical reference distribution.
    """
    weights: Dict[str, float] = adaptive_state.get("weights", DEFAULT_STRATEGY_WEIGHTS)

    active_results = [r for r in strategy_results if r.sufficient_evidence]
    insufficient_models = [r.model_name for r in strategy_results if not r.sufficient_evidence]

    # Identify best validated model (strictly requiring >= MIN_VALIDATED_SAMPLE evaluated predictions)
    validated_candidates = [
        m
        for sid, m in strategy_metrics.items()
        if sid != "ensemble" and int(m.get("evaluated_predictions", 0)) >= MIN_VALIDATED_SAMPLE
    ]
    best_validated_model: Optional[Dict[str, Any]] = None
    if validated_candidates:
        # Rank primarily by lowest Log Loss, then highest hit rate
        validated_candidates.sort(
            key=lambda m: (
                float(m["log_loss"]) if m.get("log_loss") is not None else 99.0,
                -float(m.get("hit_rate", 0.0)),
            )
        )
        top_m = validated_candidates[0]
        best_validated_model = {
            "strategy_id": top_m["strategy_id"],
            "strategy_name": top_m["strategy_name"],
            "hit_rate": top_m["hit_rate"],
            "log_loss": top_m.get("log_loss"),
            "brier_score": top_m.get("brier_score"),
            "evaluated_predictions": top_m["evaluated_predictions"],
        }

    if total_rounds < 15 or len(active_results) < 2:
        engine_status = "Sem dados suficientes"
        return {
            "engine_status": engine_status,
            "suggestion": NO_SUGGESTION,
            "probabilities": dict(THEORETICAL_PROBS),
            "statistical_confidence": 0.15,
            "confidence_label": "Insuficiente",
            "confidence_justification": (
                f"Apenas {total_rounds} resultados registados e {len(active_results)} estratégias ativas com amostra suficiente. "
                "Mínimo recomendado: 15 resultados para ativar o ensemble."
            ),
            "strategies_analyzed": len(strategy_results),
            "active_strategies_count": len(active_results),
            "agreeing_strategies": [],
            "disagreeing_strategies": [],
            "agreeing_count": 0,
            "disagreeing_count": 0,
            "divergence_score": 0.0,
            "high_divergence": False,
            "best_validated_model": best_validated_model,
            "insufficient_models": insufficient_models,
            "adaptive_diagnostics": adaptive_state.get("diagnostics", {}),
        }

    # Combine probabilities via weighted linear + geometric (log-opinion) pool
    lin_probs = {k: 0.0 for k in OUTCOMES}
    log_probs = {k: 0.0 for k in OUTCOMES}
    w_total = 0.0

    for res in active_results:
        base_w = float(weights.get(res.model_id, 1.0))
        eff_w = base_w * (0.5 + 0.5 * res.statistical_confidence)
        for k in OUTCOMES:
            p_k = max(float(res.probabilities.get(k, THEORETICAL_PROBS[k])), 1e-6)
            lin_probs[k] += eff_w * p_k
            log_probs[k] += eff_w * math.log(p_k)
        w_total += eff_w

    lin_norm = normalize_probs({k: lin_probs[k] / max(w_total, 1e-9) for k in OUTCOMES})
    log_norm = normalize_probs({k: math.exp(log_probs[k] / max(w_total, 1e-9)) for k in OUTCOMES})

    # 60% linear pool + 40% log-opinion pool, then gentle shrinkage toward theoretical baseline
    raw_combined = {k: 0.60 * lin_norm[k] + 0.40 * log_norm[k] for k in OUTCOMES}
    # Sample-aware shrinkage: avoids extreme probabilities on moderate datasets
    shrink_alpha = min(0.85, total_rounds / (total_rounds + 25.0))
    shrunk = {
        k: shrink_alpha * raw_combined[k] + (1.0 - shrink_alpha) * THEORETICAL_PROBS[k]
        for k in OUTCOMES
    }
    combined_probs = temperature_calibrate(normalize_probs(shrunk), temperature=1.08)

    # Measure strategy divergence
    jsd = _jensen_shannon_divergence([r.probabilities for r in active_results])

    # Determine leading category from calibrated combined probabilities
    top_cat = max(OUTCOMES, key=lambda k: combined_probs[k])
    sorted_p = sorted(combined_probs.values(), reverse=True)
    prob_margin = sorted_p[0] - sorted_p[1]

    agreeing = [
        {"model_id": r.model_id, "model_name": r.model_name, "prediction": r.prediction, "confidence": r.statistical_confidence}
        for r in active_results
        if r.prediction == top_cat
    ]
    disagreeing = [
        {"model_id": r.model_id, "model_name": r.model_name, "prediction": r.prediction, "confidence": r.statistical_confidence}
        for r in active_results
        if r.prediction != top_cat
    ]

    disagree_ratio = len(disagreeing) / max(len(active_results), 1)
    high_divergence = jsd >= 0.045 or disagree_ratio > 0.55

    # Compute statistical confidence
    consensus_factor = len(agreeing) / max(len(active_results), 1)
    sample_factor = min(1.0, math.log1p(total_rounds) / math.log1p(150))
    avg_strat_conf = float(np.mean([r.statistical_confidence for r in active_results]))
    conf = (
        0.35 * avg_strat_conf
        + 0.30 * consensus_factor
        + 0.20 * sample_factor
        + 0.15 * min(1.0, prob_margin * 8.0)
    )
    if high_divergence:
        conf *= 0.72
    conf = max(0.18, min(0.86, conf))

    # Abstain when margin is negligible OR severe divergence prevents reliable suggestion
    no_clear_edge = prob_margin < 0.015 and disagree_ratio >= 0.5
    should_abstain = no_clear_edge or (high_divergence and prob_margin < 0.03)
    final_suggestion = NO_SUGGESTION if should_abstain else top_cat

    if should_abstain:
        justification = (
            f"Divergência elevada entre estratégias ({len(agreeing)} concordam vs {len(disagreeing)} discordam, "
            f"JSD={jsd:.3f}) e margem probabilística reduzida ({prob_margin * 100:.1f} pp). "
            "Sistema abstém-se de sugerir entrada."
        )
    else:
        div_note = (
            f" Divergência moderada/alta assinalada ({len(disagreeing)} estratégias divergem)."
            if high_divergence
            else ""
        )
        justification = (
            f"Consenso calibrado de {len(agreeing)}/{len(active_results)} estratégias ativas para {top_cat} "
            f"(margem {prob_margin * 100:.1f} pp sobre 2ª categoria, {total_rounds} rondas analisadas).{div_note}"
        )

    return {
        "engine_status": "Ativo",
        "suggestion": final_suggestion,
        "probabilities": combined_probs,
        "statistical_confidence": round(conf, 4),
        "confidence_label": confidence_label_from_score(conf, not should_abstain),
        "confidence_justification": justification,
        "strategies_analyzed": len(strategy_results),
        "active_strategies_count": len(active_results),
        "agreeing_strategies": agreeing,
        "disagreeing_strategies": disagreeing,
        "agreeing_count": len(agreeing),
        "disagreeing_count": len(disagreeing),
        "divergence_score": round(jsd, 4),
        "high_divergence": high_divergence,
        "best_validated_model": best_validated_model,
        "insufficient_models": insufficient_models,
        "adaptive_diagnostics": adaptive_state.get("diagnostics", {}),
    }
