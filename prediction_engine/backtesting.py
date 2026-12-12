"""
Walk-Forward Temporal Backtesting & Out-of-Sample Validation Module.
Strictly prevents data leakage: at step t, strategies only see history[:t]
and are evaluated strictly on history[t].
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

from scipy.stats import binomtest

from .data_processor import NO_SUGGESTION, OUTCOMES, THEORETICAL_PROBS, StrategyResult
from .ensemble_engine import DEFAULT_STRATEGY_WEIGHTS, combine_ensemble, update_adaptive_weights
from .frequency_analysis import analyze_historical_frequency, analyze_moving_frequency
from .machine_learning import run_ml_strategies
from .markov_models import analyze_markov_models, analyze_patterns_and_transitions
from .probability_calibration import (
    expected_calibration_error,
    multiclass_brier_score,
    multiclass_log_loss,
    wilson_confidence_interval,
)
from .sequence_analysis import analyze_sequences
from .statistical_tests import analyze_statistical_tests


def run_walk_forward_backtest(
    history: Sequence[str],
    warmup: int = 25,
    max_steps: int = 120,
    ml_retrain_stride: int = 5,
) -> Dict[str, Any]:
    """
    Execute sequential walk-forward validation on `history`.
    - Only uses history[:t] to produce prediction for position t+1.
    - Evaluates prediction against history[t].
    - Compares every strategy + Ensemble against Theoretical Reference & Majority Baseline.
    """
    n = len(history)
    if n <= warmup + 5:
        return {
            "ok": False,
            "message": f"Histórico insuficiente para backtesting walk-forward ({n} rondas; mínimo: {warmup + 6}).",
            "total_rounds": n,
            "steps_evaluated": 0,
            "strategies": [],
            "baselines": {},
        }

    start_t = max(warmup, n - max_steps)

    # Accumulators per strategy_id
    records: Dict[str, Dict[str, Any]] = {}

    def _ensure(sid: str, sname: str) -> None:
        if sid not in records:
            records[sid] = {
                "strategy_id": sid,
                "strategy_name": sname,
                "predictions": [],
                "probs": [],
                "actuals": [],
                "hits": 0,
                "misses": 0,
                "abstained": 0,
            }

    adaptive_weights = dict(DEFAULT_STRATEGY_WEIGHTS)
    last_ml_results: List[StrategyResult] = []
    actual_sequence_eval: List[str] = []

    for step_idx, t in enumerate(range(start_t, n)):
        prefix = history[:t]
        actual = history[t]
        actual_sequence_eval.append(actual)

        # Build causal running metrics for adaptive weighting
        running_metrics: Dict[str, Dict[str, Any]] = {}
        for sid, rec in records.items():
            ev_n = rec["hits"] + rec["misses"]
            rec_flags = [
                1 if p == a else 0
                for p, a in zip(rec["predictions"][-20:], rec["actuals"][-20:])
                if p != NO_SUGGESTION
            ]
            running_metrics[sid] = {
                "strategy_id": sid,
                "strategy_name": rec["strategy_name"],
                "evaluated_predictions": ev_n,
                "hit_rate": (rec["hits"] / ev_n * 100.0) if ev_n > 0 else 0.0,
                "recent_20_evaluated": len(rec_flags),
                "recent_20_hit_rate": (sum(rec_flags) / len(rec_flags) * 100.0) if rec_flags else 0.0,
                "log_loss": multiclass_log_loss(rec["probs"], rec["actuals"]) if ev_n > 0 else None,
                "brier_score": multiclass_brier_score(rec["probs"], rec["actuals"]) if ev_n > 0 else None,
            }

        adaptive_state = update_adaptive_weights(running_metrics, adaptive_weights)
        adaptive_weights = adaptive_state["weights"]

        # Execute strategies strictly on `prefix`
        s_results: List[StrategyResult] = [
            analyze_historical_frequency(prefix),
            analyze_moving_frequency(prefix),
            analyze_sequences(prefix),
            analyze_markov_models(prefix),
            analyze_patterns_and_transitions(prefix),
            analyze_statistical_tests(prefix),
        ]

        # Retrain ML models periodically on causal prefix (zero leakage)
        if step_idx % ml_retrain_stride == 0 or not last_ml_results:
            last_ml_results = run_ml_strategies(prefix, registry=None, skip_heavy_oos=True)
        s_results.extend(last_ml_results)

        for r in s_results:
            _ensure(r.model_id, r.model_name)
            rec = records[r.model_id]
            if r.prediction == NO_SUGGESTION:
                rec["abstained"] += 1
            else:
                rec["predictions"].append(r.prediction)
                rec["probs"].append(r.probabilities)
                rec["actuals"].append(actual)
                if r.prediction == actual:
                    rec["hits"] += 1
                else:
                    rec["misses"] += 1

        # Ensemble prediction for step t
        ens = combine_ensemble(s_results, running_metrics, adaptive_state, total_rounds=len(prefix))
        _ensure("ensemble", "Ensemble Adaptativo")
        ens_rec = records["ensemble"]
        if ens["suggestion"] == NO_SUGGESTION:
            ens_rec["abstained"] += 1
        else:
            ens_rec["predictions"].append(ens["suggestion"])
            ens_rec["probs"].append(ens["probabilities"])
            ens_rec["actuals"].append(actual)
            if ens["suggestion"] == actual:
                ens_rec["hits"] += 1
            else:
                ens_rec["misses"] += 1

    # Baselines evaluated over the exact same range [start_t, n)
    eval_len = len(actual_sequence_eval)
    theo_probs = [dict(THEORETICAL_PROBS) for _ in actual_sequence_eval]
    theo_hits_p = sum(1 for a in actual_sequence_eval if a == "P")
    theo_hits_b = sum(1 for a in actual_sequence_eval if a == "B")
    theo_best_hits = max(theo_hits_p, theo_hits_b)
    theo_ll = multiclass_log_loss(theo_probs, actual_sequence_eval)
    theo_brier = multiclass_brier_score(theo_probs, actual_sequence_eval)

    # Causal majority-class baseline
    maj_hits = 0
    maj_probs_list: List[Dict[str, float]] = []
    for t in range(start_t, n):
        cnt = Counter(history[:t])
        maj_cat = max(OUTCOMES, key=lambda k: cnt.get(k, 0))
        tot_t = t
        maj_probs_list.append({k: cnt.get(k, 0) / tot_t for k in OUTCOMES})
        if maj_cat == history[t]:
            maj_hits += 1

    strategy_summaries: List[Dict[str, Any]] = []
    for sid, rec in records.items():
        ev = rec["hits"] + rec["misses"]
        if ev > 0:
            hr = (rec["hits"] / ev) * 100.0
            ci_lo, ci_hi = wilson_confidence_interval(rec["hits"], ev)
            ll = multiclass_log_loss(rec["probs"], rec["actuals"])
            bs = multiclass_brier_score(rec["probs"], rec["actuals"])
            ece, cal_bins = expected_calibration_error(rec["probs"], rec["actuals"])
            p_vs_theo = float(
                binomtest(rec["hits"], ev, THEORETICAL_PROBS["P"], alternative="greater").pvalue
            )
            beats_theo_ll = ll < theo_ll
            beats_theo_hr = p_vs_theo < 0.05 and hr > (THEORETICAL_PROBS["P"] * 100.0)
        else:
            hr, ci_lo, ci_hi, ll, bs, ece, cal_bins, p_vs_theo = 0.0, 0.0, 0.0, None, None, None, [], 1.0
            beats_theo_ll, beats_theo_hr = False, False

        strategy_summaries.append(
            {
                "strategy_id": sid,
                "strategy_name": rec["strategy_name"],
                "evaluated": ev,
                "abstained": rec["abstained"],
                "hits": rec["hits"],
                "misses": rec["misses"],
                "hit_rate": round(hr, 2),
                "ci_95_low_pct": round(ci_lo * 100.0, 2),
                "ci_95_high_pct": round(ci_hi * 100.0, 2),
                "log_loss": round(ll, 4) if ll is not None else None,
                "brier_score": round(bs, 4) if bs is not None else None,
                "ece": round(ece, 4) if ece is not None else None,
                "calibration_bins": cal_bins,
                "p_value_vs_theoretical": round(p_vs_theo, 4),
                "statistically_beats_reference": bool(beats_theo_hr and beats_theo_ll),
                "beats_reference_log_loss": beats_theo_ll,
            }
        )

    strategy_summaries.sort(
        key=lambda s: (
            s["log_loss"] if s["log_loss"] is not None else 99.0,
            -s["hit_rate"],
        )
    )

    return {
        "ok": True,
        "total_rounds": n,
        "warmup_rounds": start_t,
        "steps_evaluated": eval_len,
        "baselines": {
            "theoretical_bac_bo": {
                "name": "Referência Matemática Bac Bo (44.37% / 44.37% / 11.27%)",
                "hit_rate": round((theo_best_hits / eval_len) * 100.0, 2),
                "expected_pb_pct": round(THEORETICAL_PROBS["P"] * 100.0, 2),
                "log_loss": round(theo_ll, 4),
                "brier_score": round(theo_brier, 4),
            },
            "majority_class": {
                "name": "Referência Maioria Histórica Causal",
                "hit_rate": round((maj_hits / eval_len) * 100.0, 2),
                "log_loss": round(multiclass_log_loss(maj_probs_list, actual_sequence_eval), 4),
                "brier_score": round(multiclass_brier_score(maj_probs_list, actual_sequence_eval), 4),
            },
        },
        "strategies": strategy_summaries,
    }
