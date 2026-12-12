"""
Performance Tracker & Visual Hit/Miss Sequence Generator.
Calculates real-time evaluated accuracy, streaks, rolling windows (10/20/50/100),
Log Loss, Brier Score, sample sufficiency checks, and visual block history.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .data_processor import EngineStorage, OUTCOMES
from .probability_calibration import (
    multiclass_brier_score,
    multiclass_log_loss,
    wilson_confidence_interval,
)

MIN_SUFFICIENT_EVALUATED = 20


def compute_strategy_metrics(
    storage: EngineStorage,
    strategy_id: str,
    strategy_name: str,
) -> Dict[str, Any]:
    """Compute rigorous performance metrics for a given strategy from persisted immutable records."""
    rows = storage.get_predictions(strategy_id=strategy_id, include_superseded=False)
    # Sort ascending by position for streak & evolution computation
    rows_asc = sorted(rows, key=lambda r: (int(r["position"]), str(r["created_at"])))

    evaluated = [r for r in rows_asc if r["evaluation_status"] in ("HIT", "MISS")]
    pending = [r for r in rows_asc if r["evaluation_status"] == "PENDING"]
    abstained = [r for r in rows_asc if r["evaluation_status"] == "ABSTAINED"]

    total_eval = len(evaluated)
    hits = sum(1 for r in evaluated if r["evaluation_status"] == "HIT")
    misses = total_eval - hits

    hit_rate = round((hits / total_eval) * 100.0, 2) if total_eval > 0 else 0.0
    miss_rate = round((misses / total_eval) * 100.0, 2) if total_eval > 0 else 0.0

    # Streaks
    best_hit_streak = 0
    worst_miss_streak = 0
    cur_hit_s = 0
    cur_miss_s = 0
    for r in evaluated:
        if r["evaluation_status"] == "HIT":
            cur_hit_s += 1
            cur_miss_s = 0
            best_hit_streak = max(best_hit_streak, cur_hit_s)
        else:
            cur_miss_s += 1
            cur_hit_s = 0
            worst_miss_streak = max(worst_miss_streak, cur_miss_s)

    # Current consecutive streak
    current_consecutive_hits = cur_hit_s
    current_consecutive_misses = cur_miss_s

    # Rolling windows: 10, 20, 50, 100
    rolling: Dict[str, Dict[str, Any]] = {}
    for w in (10, 20, 50, 100):
        sub = evaluated[-w:]
        sub_n = len(sub)
        sub_hits = sum(1 for r in sub if r["evaluation_status"] == "HIT")
        rolling[f"last_{w}"] = {
            "window": w,
            "evaluated": sub_n,
            "hits": sub_hits,
            "misses": sub_n - sub_hits,
            "hit_rate": round((sub_hits / sub_n) * 100.0, 2) if sub_n > 0 else 0.0,
        }

    # Log Loss & Brier Score on evaluated predictions
    probs_list = [
        {"P": float(r["prob_p"]), "B": float(r["prob_b"]), "T": float(r["prob_t"])}
        for r in evaluated
    ]
    actuals = [str(r["actual_outcome"]) for r in evaluated]
    log_loss = round(multiclass_log_loss(probs_list, actuals), 4) if total_eval > 0 else None
    brier = round(multiclass_brier_score(probs_list, actuals), 4) if total_eval > 0 else None

    ci_lo, ci_hi = wilson_confidence_interval(hits, total_eval)

    return {
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "total_predictions": len(rows_asc),
        "evaluated_predictions": total_eval,
        "pending_predictions": len(pending),
        "abstained_predictions": len(abstained),
        "hits": hits,
        "misses": misses,
        "hit_rate": hit_rate,
        "miss_rate": miss_rate,
        "recent_20_hit_rate": rolling["last_20"]["hit_rate"],
        "recent_20_evaluated": rolling["last_20"]["evaluated"],
        "best_hit_streak": best_hit_streak,
        "worst_miss_streak": worst_miss_streak,
        "current_consecutive_hits": current_consecutive_hits,
        "current_consecutive_misses": current_consecutive_misses,
        "rolling": rolling,
        "log_loss": log_loss,
        "brier_score": brier,
        "ci_95_low_pct": round(ci_lo * 100.0, 2),
        "ci_95_high_pct": round(ci_hi * 100.0, 2),
        "sample_sufficient": total_eval >= MIN_SUFFICIENT_EVALUATED,
    }


def get_visual_history_bar(
    storage: EngineStorage,
    strategy_id: str = "ensemble",
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """
    Build visual block items for the horizontal Hit/Miss bar.
    Includes HIT, MISS, and PENDING predictions (excluding ABSTAINED from hit-rate math,
    while optionally showing pending at the end).
    """
    rows = storage.get_predictions(strategy_id=strategy_id, include_superseded=False)
    # Include HIT, MISS, PENDING (most recent `limit` in chronological order)
    filtered = [
        r for r in rows if r["evaluation_status"] in ("HIT", "MISS", "PENDING")
    ]
    filtered_asc = sorted(filtered, key=lambda r: (int(r["position"]), str(r["created_at"])))
    recent = filtered_asc[-limit:]

    blocks: List[Dict[str, Any]] = []
    for r in recent:
        sugg = str(r["suggested_outcome"])
        est_prob = 0.0
        if sugg in OUTCOMES:
            est_prob = float(r[f"prob_{sugg.lower()}"])
        else:
            est_prob = max(float(r["prob_p"]), float(r["prob_b"]), float(r["prob_t"]))

        blocks.append(
            {
                "id": r["id"],
                "position": int(r["position"]),
                "suggested_outcome": sugg,
                "actual_outcome": r["actual_outcome"],
                "strategy_id": r["strategy_id"],
                "strategy_name": r["strategy_name"],
                "status": r["evaluation_status"],  # HIT | MISS | PENDING
                "created_at": r["created_at"],
                "evaluated_at": r["evaluated_at"],
                "estimated_probability": round(est_prob * 100.0, 2),
                "probs": {
                    "P": round(float(r["prob_p"]) * 100.0, 2),
                    "B": round(float(r["prob_b"]) * 100.0, 2),
                    "T": round(float(r["prob_t"]) * 100.0, 2),
                },
            }
        )
    return blocks


def get_accuracy_evolution_series(
    storage: EngineStorage, strategy_id: str = "ensemble"
) -> List[Dict[str, Any]]:
    """Return cumulative & rolling-20 hit rate series across evaluated positions for plotting."""
    rows = storage.get_predictions(strategy_id=strategy_id, include_superseded=False)
    evaluated = sorted(
        [r for r in rows if r["evaluation_status"] in ("HIT", "MISS")],
        key=lambda r: int(r["position"]),
    )
    series: List[Dict[str, Any]] = []
    cum_hits = 0
    recent_flags: List[int] = []

    for idx, r in enumerate(evaluated, start=1):
        is_hit = 1 if r["evaluation_status"] == "HIT" else 0
        cum_hits += is_hit
        recent_flags.append(is_hit)
        if len(recent_flags) > 20:
            recent_flags.pop(0)
        series.append(
            {
                "index": idx,
                "position": int(r["position"]),
                "cumulative_hit_rate": round((cum_hits / idx) * 100.0, 2),
                "rolling_20_hit_rate": round((sum(recent_flags) / len(recent_flags)) * 100.0, 2),
            }
        )
    return series
