"""
Strategy 4: Markov Transition Models (1st, 2nd, and 3rd order with support counts)
Strategy 5: Pattern & Transition Matrix Analysis (recurring n-grams & statistical filtering)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

from scipy.stats import binomtest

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
)


def _markov_order_estimate(
    history: Sequence[str], order: int, alpha: float = 1.0
) -> Dict[str, Any]:
    n = len(history)
    if n <= order:
        return {
            "order": order,
            "available": False,
            "context": None,
            "observations": 0,
            "raw_counts": {k: 0 for k in OUTCOMES},
            "probabilities": dict(THEORETICAL_PROBS),
        }

    transitions: Dict[Tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for i in range(n - order):
        ctx = tuple(history[i : i + order])
        nxt = history[i + order]
        transitions[ctx][nxt] += 1

    current_ctx = tuple(history[-order:])
    ctx_counts = transitions.get(current_ctx, Counter())
    obs_count = sum(ctx_counts.values())

    # Dirichlet/Laplace smoothed conditional probabilities anchored on theoretical priors
    prior_total = alpha * 3.0
    probs = {
        k: (ctx_counts.get(k, 0) + prior_total * THEORETICAL_PROBS[k])
        / (obs_count + prior_total)
        for k in OUTCOMES
    }
    probs = normalize_probs(probs)

    return {
        "order": order,
        "available": obs_count > 0,
        "context": "-".join(current_ctx),
        "observations": obs_count,
        "raw_counts": {k: ctx_counts.get(k, 0) for k in OUTCOMES},
        "probabilities": probs,
    }


def _build_transition_matrix(history: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    matrix: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, Counter[str]] = {k: Counter() for k in OUTCOMES}
    for i in range(len(history) - 1):
        counts[history[i]][history[i + 1]] += 1

    for src in OUTCOMES:
        row_total = sum(counts[src].values())
        matrix[src] = {
            "total": row_total,
            "counts": {dst: counts[src].get(dst, 0) for dst in OUTCOMES},
            "probabilities": {
                dst: round(counts[src].get(dst, 0) / row_total, 4)
                if row_total > 0
                else round(THEORETICAL_PROBS[dst], 4)
                for dst in OUTCOMES
            },
        }
    return matrix


def analyze_markov_models(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 4 — Cadeias de Markov (1ª, 2ª e 3ª Ordem):
    Computes conditional probabilities across orders 1, 2, 3 and tracks exact
    observation counts supporting each estimate. Combines orders dynamically
    based on observation support.
    """
    n = len(history)
    if n < 15:
        return StrategyResult(
            model_id="markov_chain",
            model_name="Cadeias de Markov",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Dados insuficientes para Cadeias de Markov ({n} rondas; mínimo: 15).",
            historical_metrics=historical_metrics or {},
            details={"orders": {}, "transition_matrix": {}},
        )

    m1 = _markov_order_estimate(history, 1, alpha=2.5)
    m2 = _markov_order_estimate(history, 2, alpha=3.5)
    m3 = _markov_order_estimate(history, 3, alpha=4.5) if n >= 30 else {
        "order": 3,
        "available": False,
        "context": "-".join(history[-3:]) if n >= 3 else None,
        "observations": 0,
        "raw_counts": {k: 0 for k in OUTCOMES},
        "probabilities": dict(THEORETICAL_PROBS),
    }

    # Dynamic backoff / reliability weighting by effective observation support
    w1 = min(1.0, m1["observations"] / 20.0) * 0.45
    w2 = min(1.0, m2["observations"] / 15.0) * 0.35 if m2["observations"] >= 4 else 0.0
    w3 = min(1.0, m3["observations"] / 12.0) * 0.25 if m3["observations"] >= 5 else 0.0
    w_sum = w1 + w2 + w3

    if w_sum <= 0:
        blended = dict(THEORETICAL_PROBS)
    else:
        blended = {
            k: (
                w1 * m1["probabilities"][k]
                + w2 * m2["probabilities"][k]
                + w3 * m3["probabilities"][k]
            )
            / w_sum
            for k in OUTCOMES
        }
        blended = normalize_probs(blended)

    total_obs = m1["observations"] + m2["observations"] + m3["observations"]
    best_cat = max(OUTCOMES, key=lambda k: blended[k])
    sorted_p = sorted(blended.values(), reverse=True)
    margin = sorted_p[0] - sorted_p[1]

    sufficient = n >= 18 and m1["observations"] >= 5
    conf = min(
        0.82,
        max(
            0.22,
            0.25
            + 0.25 * min(1.0, m1["observations"] / 40.0)
            + 0.15 * min(1.0, m2["observations"] / 20.0)
            + min(0.25, margin * 3.0),
        ),
    )

    return StrategyResult(
        model_id="markov_chain",
        model_name="Cadeias de Markov",
        prediction=best_cat if sufficient else NO_SUGGESTION,
        probabilities=blended,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient),
        sufficient_evidence=sufficient,
        justification=(
            f"Ordem 1 ({m1['context']}): {m1['observations']} obs. | "
            f"Ordem 2 ({m2['context']}): {m2['observations']} obs. | "
            f"Ordem 3 ({m3['context']}): {m3['observations']} obs."
        ),
        historical_metrics=historical_metrics or {},
        details={
            "orders": {"order_1": m1, "order_2": m2, "order_3": m3},
            "total_context_observations": total_obs,
            "transition_matrix": _build_transition_matrix(history),
        },
    )


def analyze_patterns_and_transitions(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 5 — Análise de Padrões e Transições:
    Evaluates transition matrices, recurring n-gram combinations (2 to 4),
    compares matching historical contexts, and explicitly flags patterns lacking
    statistical significance (binomial test vs theoretical baseline).
    """
    n = len(history)
    if n < 20:
        return StrategyResult(
            model_id="pattern_transition",
            model_name="Padrões e Transições",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Amostra insuficiente para validação de padrões ({n} rondas; mínimo: 20).",
            historical_metrics=historical_metrics or {},
            details={"top_patterns": [], "insufficient_evidence_patterns": []},
        )

    # Scan recurring context -> next patterns of lengths 2 and 3
    pattern_records: List[Dict[str, Any]] = []
    for k_len in (2, 3):
        ctx_map: Dict[Tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for i in range(n - k_len):
            ctx_map[tuple(history[i : i + k_len])][history[i + k_len]] += 1
        for ctx, cnts in ctx_map.items():
            tot = sum(cnts.values())
            if tot < 3:
                continue
            dom = max(OUTCOMES, key=lambda o: cnts.get(o, 0))
            dom_cnt = cnts.get(dom, 0)
            p_val = float(binomtest(dom_cnt, tot, THEORETICAL_PROBS[dom], alternative="greater").pvalue)
            pattern_records.append(
                {
                    "context": "-".join(ctx),
                    "length": k_len,
                    "occurrences": tot,
                    "dominant_next": dom,
                    "dominant_count": dom_cnt,
                    "empirical_rate_pct": round((dom_cnt / tot) * 100.0, 1),
                    "p_value": round(p_val, 4),
                    "statistically_supported": bool(tot >= 8 and p_val < 0.05),
                }
            )

    pattern_records.sort(key=lambda r: (r["statistically_supported"], r["occurrences"]), reverse=True)
    supported_patterns = [p for p in pattern_records if p["statistically_supported"]]
    weak_patterns = [p for p in pattern_records if not p["statistically_supported"]]

    # Match current context (length 3, then length 2)
    matched_probs = dict(THEORETICAL_PROBS)
    matched_support = 0
    matched_p_val = 1.0
    matched_ctx_str = ""

    for k_len in (3, 2):
        if n <= k_len:
            continue
        cur_ctx = tuple(history[-k_len:])
        next_outcomes = [
            history[i + k_len]
            for i in range(n - k_len)
            if tuple(history[i : i + k_len]) == cur_ctx
        ]
        if len(next_outcomes) >= 5:
            cnts = Counter(next_outcomes)
            tot = len(next_outcomes)
            emp = {k: cnts.get(k, 0) / tot for k in OUTCOMES}
            matched_probs = shrink_to_theoretical_prior(emp, sample_size=tot, prior_strength=24.0)
            matched_support = tot
            matched_ctx_str = "-".join(cur_ctx)
            dom = max(OUTCOMES, key=lambda o: cnts.get(o, 0))
            matched_p_val = float(
                binomtest(cnts.get(dom, 0), tot, THEORETICAL_PROBS[dom], alternative="greater").pvalue
            )
            break

    best_cat = max(OUTCOMES, key=lambda k: matched_probs[k])
    sorted_p = sorted(matched_probs.values(), reverse=True)
    margin = sorted_p[0] - sorted_p[1]

    # Do NOT predict strongly if pattern lacks statistical support
    has_stat_evidence = matched_support >= 6 and (matched_p_val < 0.25 or margin >= 0.06)
    sufficient = n >= 20 and matched_support >= 6
    conf = min(
        0.78,
        max(
            0.20,
            0.22
            + (0.20 if matched_p_val < 0.05 else 0.06)
            + 0.20 * min(1.0, matched_support / 25.0)
            + min(0.20, margin * 2.5),
        ),
    )

    return StrategyResult(
        model_id="pattern_transition",
        model_name="Padrões e Transições",
        prediction=best_cat if (sufficient and has_stat_evidence) else NO_SUGGESTION,
        probabilities=matched_probs,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient and has_stat_evidence),
        sufficient_evidence=sufficient and has_stat_evidence,
        justification=(
            f"Contexto atual ({matched_ctx_str or 'N/D'}): {matched_support} ocorrências semelhantes "
            f"(p={matched_p_val:.3f}). Padrões validados: {len(supported_patterns)}; "
            f"padrões sem evidência suficiente filtrados: {len(weak_patterns)}."
        ),
        historical_metrics=historical_metrics or {},
        details={
            "matched_context": matched_ctx_str,
            "matched_support": matched_support,
            "matched_p_value": round(matched_p_val, 4),
            "top_patterns": pattern_records[:10],
            "validated_patterns_count": len(supported_patterns),
            "insufficient_evidence_patterns_count": len(weak_patterns),
            "transition_matrix": _build_transition_matrix(history),
        },
    )
