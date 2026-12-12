"""
Strategy 3: Sequence & Streak Analysis
Analyzes consecutive runs, alternation vs repetition dynamics, and historical
outcomes following similar streak lengths without assuming gambler's fallacy.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np

from .data_processor import (
    NO_SUGGESTION,
    OUTCOMES,
    THEORETICAL_PROBS,
    StrategyResult,
)
from .probability_calibration import (
    confidence_label_from_score,
    shrink_to_theoretical_prior,
)


def _extract_runs(history: Sequence[str]) -> List[Dict[str, Any]]:
    if not history:
        return []
    runs: List[Dict[str, Any]] = []
    cur = history[0]
    length = 1
    start_idx = 0
    for idx in range(1, len(history)):
        if history[idx] == cur:
            length += 1
        else:
            runs.append(
                {
                    "outcome": cur,
                    "length": length,
                    "start_pos": start_idx + 1,
                    "end_pos": idx,
                }
            )
            cur = history[idx]
            length = 1
            start_idx = idx
    runs.append(
        {
            "outcome": cur,
            "length": length,
            "start_pos": start_idx + 1,
            "end_pos": len(history),
        }
    )
    return runs


def analyze_sequences(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 3 — Análise de Sequências:
    Measures streaks, alternation vs repetition rates, and empirically compares
    the current streak context against past occurrences of streaks with >= length.
    Does NOT assume a streak must end or continue.
    """
    n = len(history)
    if n < 12:
        return StrategyResult(
            model_id="sequence_analysis",
            model_name="Análise de Sequências",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Histórico insuficiente para análise de sequências ({n} rondas; mínimo: 12).",
            historical_metrics=historical_metrics or {},
            details={"current_streak": None, "runs_summary": {}},
        )

    runs = _extract_runs(history)
    current_outcome = history[-1]
    current_streak_len = runs[-1]["length"]

    # Overall alternation vs repetition rates (adjacent transitions)
    transitions = [(history[i], history[i + 1]) for i in range(n - 1)]
    repetitions = sum(1 for a, b in transitions if a == b)
    alternations = len(transitions) - repetitions
    repetition_rate = repetitions / max(len(transitions), 1)
    alternation_rate = alternations / max(len(transitions), 1)

    # Recent 20 alternation rate
    recent_trans = transitions[-20:]
    recent_alt_rate = (
        sum(1 for a, b in recent_trans if a != b) / max(len(recent_trans), 1)
    )

    # Empirical outcomes immediately following an identical streak context
    # Look for positions t < n-1 where the trailing run ending at t matches
    # (current_outcome, streak >= min(current_streak_len, 3))
    target_len = min(current_streak_len, 3)
    matched_next: List[str] = []
    exact_matched_next: List[str] = []

    run_len_at = 0
    prev_val = None
    for idx in range(n - 1):
        val = history[idx]
        run_len_at = run_len_at + 1 if val == prev_val else 1
        prev_val = val
        if val == current_outcome:
            if run_len_at >= target_len:
                matched_next.append(history[idx + 1])
            if run_len_at == current_streak_len:
                exact_matched_next.append(history[idx + 1])

    # Choose the context with stronger empirical support
    used_next = exact_matched_next if len(exact_matched_next) >= 8 else matched_next
    support_count = len(used_next)

    if support_count >= 5:
        counts = Counter(used_next)
        emp = {k: counts.get(k, 0) / support_count for k in OUTCOMES}
        probs = shrink_to_theoretical_prior(emp, sample_size=support_count, prior_strength=18.0)
    else:
        # Fall back gently to empirical repetition/alternation balance + theoretical distribution
        opp = "B" if current_outcome == "P" else ("P" if current_outcome == "B" else None)
        emp = dict(THEORETICAL_PROBS)
        if opp:
            non_tie = 1.0 - THEORETICAL_PROBS["T"]
            # Modulate slightly only by observed empirical repetition rate shrunk toward 0.4437
            adj_rep = 0.5 * repetition_rate + 0.5 * 0.4437
            emp[current_outcome] = non_tie * adj_rep
            emp[opp] = non_tie * (1.0 - adj_rep)
        probs = shrink_to_theoretical_prior(emp, sample_size=n, prior_strength=35.0)

    # Max streak lengths observed per outcome
    max_streaks = {k: 0 for k in OUTCOMES}
    avg_streaks = {k: 0.0 for k in OUTCOMES}
    for k in OUTCOMES:
        k_lens = [r["length"] for r in runs if r["outcome"] == k]
        max_streaks[k] = max(k_lens) if k_lens else 0
        avg_streaks[k] = round(float(np.mean(k_lens)), 2) if k_lens else 0.0

    best_cat = max(OUTCOMES, key=lambda k: probs[k])
    sorted_p = sorted(probs.values(), reverse=True)
    margin = sorted_p[0] - sorted_p[1]

    sufficient = n >= 18 and support_count >= 5
    conf = min(
        0.78,
        max(0.22, 0.25 + 0.25 * min(1.0, support_count / 30.0) + min(0.30, margin * 3.0)),
    )

    return StrategyResult(
        model_id="sequence_analysis",
        model_name="Análise de Sequências",
        prediction=best_cat if sufficient else NO_SUGGESTION,
        probabilities=probs,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient),
        sufficient_evidence=sufficient,
        justification=(
            f"Sequência atual: {current_streak_len}x {current_outcome}. "
            f"Contextos semelhantes no histórico: {support_count} observações. "
            f"Taxa de alternância: {alternation_rate * 100:.1f}% (recente 20: {recent_alt_rate * 100:.1f}%)."
        ),
        historical_metrics=historical_metrics or {},
        details={
            "current_streak": {
                "outcome": current_outcome,
                "length": current_streak_len,
            },
            "repetition_rate_pct": round(repetition_rate * 100.0, 2),
            "alternation_rate_pct": round(alternation_rate * 100.0, 2),
            "recent_20_alternation_pct": round(recent_alt_rate * 100.0, 2),
            "similar_context_support": support_count,
            "exact_streak_support": len(exact_matched_next),
            "max_streaks": max_streaks,
            "avg_streaks": avg_streaks,
            "total_runs": len(runs),
            "gamblers_fallacy_note": "Sem assunção determinística de reversão ou continuação da sequência.",
        },
    )
