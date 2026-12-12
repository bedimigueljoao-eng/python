"""
Strategy 6: Rigorous Statistical Hypothesis Testing & Distribution Diagnostics
- Chi-square goodness-of-fit vs theoretical Bac Bo odds
- Chi-square test of independence (1st-order transitions)
- Lag-1/2/3 autocorrelation
- Wald-Wolfowitz runs test (on P/B sequence)
- Recent vs historical distribution shift test
- 95% Wilson confidence intervals
- Holm-Bonferroni correction for multiple hypothesis tests
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import chi2_contingency, chisquare, norm

from .data_processor import (
    NO_SUGGESTION,
    OUTCOMES,
    THEORETICAL_PROBS,
    StrategyResult,
)
from .probability_calibration import (
    confidence_label_from_score,
    shrink_to_theoretical_prior,
    wilson_confidence_interval,
)


def _holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down correction for multiple tests."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(items):
        adj = min(1.0, p_raw * (m - idx))
        running_max = max(running_max, adj)
        adjusted[name] = {
            "raw_p": round(float(p_raw), 5),
            "holm_adjusted_p": round(float(running_max), 5),
            "significant_0_05": bool(running_max < 0.05),
        }
    return adjusted


def _runs_test_pb(history: Sequence[str]) -> Dict[str, Any]:
    """Wald-Wolfowitz runs test on non-Tie (P vs B) outcomes."""
    pb = [x for x in history if x in ("P", "B")]
    n = len(pb)
    n1 = sum(1 for x in pb if x == "P")
    n2 = n - n1
    if n < 15 or n1 < 3 or n2 < 3:
        return {"available": False, "z_stat": 0.0, "p_value": 1.0, "runs": 0}

    runs = 1 + sum(1 for i in range(1, n) if pb[i] != pb[i - 1])
    expected_runs = 1.0 + (2.0 * n1 * n2) / n
    var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n)) / ((n ** 2) * (n - 1.0))
    if var_runs <= 0:
        return {"available": False, "z_stat": 0.0, "p_value": 1.0, "runs": runs}

    z = (runs - expected_runs) / math.sqrt(var_runs)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {
        "available": True,
        "n_pb": n,
        "runs": runs,
        "expected_runs": round(expected_runs, 2),
        "z_stat": round(z, 3),
        "p_value": round(p_val, 5),
    }


def _autocorrelation(series: np.ndarray, lag: int) -> float:
    if len(series) <= lag + 2:
        return 0.0
    x1 = series[:-lag]
    x2 = series[lag:]
    if np.std(x1) < 1e-9 or np.std(x2) < 1e-9:
        return 0.0
    return float(np.corrcoef(x1, x2)[0, 1])


def analyze_statistical_tests(
    history: Sequence[str], historical_metrics: Dict[str, Any] | None = None
) -> StrategyResult:
    """
    Strategy 6 — Análise Estatística Rigorosa:
    Runs goodness-of-fit, independence, autocorrelation, runs test, shift detection,
    confidence intervals, and Holm-Bonferroni correction.
    """
    n = len(history)
    if n < 20:
        return StrategyResult(
            model_id="statistical_tests",
            model_name="Análise Estatística",
            prediction=NO_SUGGESTION,
            probabilities=dict(THEORETICAL_PROBS),
            data_used=n,
            statistical_confidence=0.15,
            confidence_label="Insuficiente",
            sufficient_evidence=False,
            justification=f"Mínimo de 20 rondas necessário para testes estatísticos válidos (atual: {n}).",
            historical_metrics=historical_metrics or {},
            details={"tests": {}, "holm_bonferroni": {}, "confidence_intervals": {}},
        )

    counts = {k: sum(1 for x in history if x == k) for k in OUTCOMES}
    obs_arr = np.array([counts[k] for k in OUTCOMES], dtype=np.float64)
    exp_arr = np.array([THEORETICAL_PROBS[k] * n for k in OUTCOMES], dtype=np.float64)

    # 1. Chi-square goodness-of-fit vs theoretical Bac Bo
    chi2_gof_stat, chi2_gof_p = chisquare(f_obs=obs_arr, f_exp=exp_arr)

    # 2. Chi-square test of independence on 1st-order transition table
    trans_table = np.zeros((3, 3), dtype=np.float64)
    idx_map = {"P": 0, "B": 1, "T": 2}
    for i in range(n - 1):
        trans_table[idx_map[history[i]], idx_map[history[i + 1]]] += 1.0
    # Keep non-zero rows/cols
    non_zero_rows = trans_table.sum(axis=1) > 0
    non_zero_cols = trans_table.sum(axis=0) > 0
    sub_table = trans_table[np.ix_(non_zero_rows, non_zero_cols)]
    if sub_table.shape[0] >= 2 and sub_table.shape[1] >= 2 and np.all(sub_table.sum(axis=1) > 0):
        chi2_ind_stat, chi2_ind_p, _, _ = chi2_contingency(sub_table)
    else:
        chi2_ind_stat, chi2_ind_p = 0.0, 1.0

    # 3. Autocorrelation on binary Player indicator (P=1, non-P=0)
    p_series = np.array([1.0 if x == "P" else 0.0 for x in history], dtype=np.float64)
    acf1 = _autocorrelation(p_series, 1)
    acf2 = _autocorrelation(p_series, 2)
    acf3 = _autocorrelation(p_series, 3)
    # Approximate p-value for lag-1 autocorrelation under H0: 1/sqrt(n)
    acf1_z = acf1 * math.sqrt(max(n - 1, 1))
    acf1_p = float(2.0 * (1.0 - norm.cdf(abs(acf1_z))))

    # 4. Runs test (P vs B)
    runs_info = _runs_test_pb(history)

    # 5. Distribution shift (recent 25% vs earlier 75%)
    shift_p = 1.0
    shift_stat = 0.0
    if n >= 32:
        split = max(16, int(n * 0.7))
        early_cnt = [sum(1 for x in history[:split] if x == k) for k in OUTCOMES]
        late_cnt = [sum(1 for x in history[split:] if x == k) for k in OUTCOMES]
        cont = np.array([early_cnt, late_cnt], dtype=np.float64)
        valid_cols = cont.sum(axis=0) > 0
        cont = cont[:, valid_cols]
        if cont.shape[1] >= 2:
            shift_stat, shift_p, _, _ = chi2_contingency(cont)

    # Holm-Bonferroni correction across all hypothesis tests
    raw_p_map = {
        "chi2_goodness_of_fit": float(chi2_gof_p),
        "chi2_independence": float(chi2_ind_p),
        "autocorrelation_lag1": float(acf1_p),
        "runs_test_pb": float(runs_info["p_value"]),
        "distribution_shift": float(shift_p),
    }
    corrected = _holm_bonferroni(raw_p_map)
    any_significant = any(v["significant_0_05"] for v in corrected.values())

    # 95% Wilson CIs for each outcome
    ci_95 = {
        k: {
            "empirical_pct": round((counts[k] / n) * 100.0, 2),
            "theoretical_pct": round(THEORETICAL_PROBS[k] * 100.0, 2),
            "ci_low_pct": round(lo * 100.0, 2),
            "ci_high_pct": round(hi * 100.0, 2),
        }
        for k in OUTCOMES
        for lo, hi in [wilson_confidence_interval(counts[k], n)]
    }

    # Only deviate meaningfully from theoretical priors if corrected tests show departure from independence/uniformity
    emp_probs = {k: counts[k] / n for k in OUTCOMES}
    if corrected["chi2_independence"]["significant_0_05"]:
        last_idx = idx_map[history[-1]]
        row = trans_table[last_idx]
        row_tot = float(np.sum(row))
        cond_emp = {k: float(row[idx_map[k]] / row_tot) for k in OUTCOMES} if row_tot > 0 else emp_probs
        probs = shrink_to_theoretical_prior(cond_emp, sample_size=int(row_tot), prior_strength=15.0)
    elif corrected["chi2_goodness_of_fit"]["significant_0_05"]:
        probs = shrink_to_theoretical_prior(emp_probs, sample_size=n, prior_strength=25.0)
    else:
        # Honest statistical discipline: stick very close to theoretical probabilities when H0 is not rejected
        probs = shrink_to_theoretical_prior(emp_probs, sample_size=n, prior_strength=80.0)

    best_cat = max(OUTCOMES, key=lambda k: probs[k])
    # If NO test is significant after Holm-Bonferroni correction, honestly report NO_SUGGESTION or very low confidence
    conf = 0.68 if any_significant else 0.30
    sufficient = n >= 20 and any_significant

    justification = (
        "Desvio estatisticamente significativo detetado após correção de Holm-Bonferroni (p_adj < 0.05)."
        if any_significant
        else "Sem evidência estatística significativa contra independência/distribuição teórica (p_adj >= 0.05 após Holm-Bonferroni)."
    )

    return StrategyResult(
        model_id="statistical_tests",
        model_name="Análise Estatística",
        prediction=best_cat if any_significant else NO_SUGGESTION,
        probabilities=probs,
        data_used=n,
        statistical_confidence=round(conf, 4),
        confidence_label=confidence_label_from_score(conf, sufficient),
        sufficient_evidence=sufficient,
        justification=justification,
        historical_metrics=historical_metrics or {},
        details={
            "any_significant_after_holm": any_significant,
            "holm_bonferroni": corrected,
            "tests": {
                "chi2_goodness_of_fit": {"stat": round(float(chi2_gof_stat), 3), "p": round(float(chi2_gof_p), 5)},
                "chi2_independence": {"stat": round(float(chi2_ind_stat), 3), "p": round(float(chi2_ind_p), 5)},
                "autocorrelation": {"lag1": round(acf1, 4), "lag2": round(acf2, 4), "lag3": round(acf3, 4)},
                "runs_test": runs_info,
                "distribution_shift": {"stat": round(float(shift_stat), 3), "p": round(float(shift_p), 5)},
            },
            "confidence_intervals": ci_95,
        },
    )
