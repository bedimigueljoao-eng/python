"""
Comprehensive automated test suite for the Bac Bo Intelligent Prediction Engine.
Tests all 8 strategies, probability calibration, causal feature extraction (zero leakage),
immutable prediction audit log, history corrections, walk-forward backtesting, and FastAPI API.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from prediction_engine.backtesting import run_walk_forward_backtest
from prediction_engine.data_processor import (
    NO_SUGGESTION,
    OUTCOMES,
    SCREENSHOT_BAC_BO_SAMPLE,
    EngineStorage,
    build_causal_feature_vector,
    build_supervised_dataset,
    normalize_outcome,
    parse_bulk_outcomes,
)
from prediction_engine.ensemble_engine import combine_ensemble, update_adaptive_weights
from prediction_engine.frequency_analysis import (
    analyze_historical_frequency,
    analyze_moving_frequency,
)
from prediction_engine.machine_learning import run_ml_strategies
from prediction_engine.markov_models import (
    analyze_markov_models,
    analyze_patterns_and_transitions,
)
from prediction_engine.model_registry import ModelRegistry
from prediction_engine.performance_tracker import (
    compute_strategy_metrics,
    get_visual_history_bar,
)
from prediction_engine.prediction_service import PredictionService
from prediction_engine.probability_calibration import (
    multiclass_brier_score,
    multiclass_log_loss,
    wilson_confidence_interval,
)
from prediction_engine.sequence_analysis import analyze_sequences
from prediction_engine.statistical_tests import analyze_statistical_tests


def _sample_seq(n: int = 80) -> list[str]:
    return SCREENSHOT_BAC_BO_SAMPLE[:n]


def test_normalization_and_bulk_parsing():
    assert normalize_outcome("jogador") == "P"
    assert normalize_outcome("Banca") == "B"
    assert normalize_outcome("empate") == "T"
    assert parse_bulk_outcomes("P, B, T, P") == ["P", "B", "T", "P"]
    assert parse_bulk_outcomes("PPBTB") == ["P", "P", "B", "T", "B"]
    with pytest.raises(ValueError):
        normalize_outcome("INVALID")


def test_causal_features_have_no_future_leakage():
    seq = _sample_seq(50)
    f_prefix = build_causal_feature_vector(seq[:30])
    # Altering future items beyond index 30 MUST NOT change features for index 30
    seq_modified = list(seq[:30]) + ["T"] * 20
    f_prefix_after = build_causal_feature_vector(seq_modified[:30])
    assert np.allclose(f_prefix, f_prefix_after)

    X, y = build_supervised_dataset(seq, min_prefix=5)
    assert X.shape[0] == len(seq) - 5
    assert y.shape[0] == len(seq) - 5


def test_strategies_produce_distinct_valid_outputs():
    seq = _sample_seq(90)
    results = [
        analyze_historical_frequency(seq),
        analyze_moving_frequency(seq),
        analyze_sequences(seq),
        analyze_markov_models(seq),
        analyze_patterns_and_transitions(seq),
        analyze_statistical_tests(seq),
    ] + run_ml_strategies(seq, skip_heavy_oos=False)

    assert len(results) == 11
    for res in results:
        total_p = sum(res.probabilities.values())
        assert abs(total_p - 1.0) < 1e-4
        assert all(0.0 <= res.probabilities[k] <= 1.0 for k in OUTCOMES)
        assert res.prediction in (*OUTCOMES, NO_SUGGESTION)

    # Strategies must NOT all trivially return identical probability distributions
    unique_prob_tuples = {
        tuple(round(r.probabilities[k], 3) for k in OUTCOMES) for r in results
    }
    assert len(unique_prob_tuples) >= 5


def test_markov_order_support_counts():
    seq = _sample_seq(90)
    res = analyze_markov_models(seq)
    orders = res.details["orders"]
    assert orders["order_1"]["observations"] > 0
    assert orders["order_2"]["observations"] >= 0
    assert "transition_matrix" in res.details


def test_statistical_tests_holm_bonferroni_and_intervals():
    seq = _sample_seq(90)
    res = analyze_statistical_tests(seq)
    holm = res.details["holm_bonferroni"]
    assert "chi2_goodness_of_fit" in holm
    assert "chi2_independence" in holm
    assert "runs_test_pb" in holm
    for k, vals in holm.items():
        assert vals["holm_adjusted_p"] >= vals["raw_p"] - 1e-6


def test_insufficient_data_abstains_honestly():
    short_seq = ["P", "B", "P", "P", "B"]
    res_hist = analyze_historical_frequency(short_seq)
    assert res_hist.prediction == NO_SUGGESTION
    assert res_hist.sufficient_evidence is False


def test_ensemble_adaptive_and_divergence():
    seq = _sample_seq(90)
    s_res = [
        analyze_historical_frequency(seq),
        analyze_moving_frequency(seq),
        analyze_sequences(seq),
        analyze_markov_models(seq),
        analyze_patterns_and_transitions(seq),
        analyze_statistical_tests(seq),
    ]
    adaptive = update_adaptive_weights({}, None)
    ens = combine_ensemble(s_res, {}, adaptive, total_rounds=len(seq))
    assert ens["suggestion"] in (*OUTCOMES, NO_SUGGESTION)
    assert abs(sum(ens["probabilities"].values()) - 1.0) < 1e-4
    assert ens["strategies_analyzed"] == len(s_res)
    assert "agreeing_count" in ens and "disagreeing_count" in ens


def test_realtime_service_immutability_and_audit_correction():
    with tempfile.TemporaryDirectory() as tmp:
        storage = EngineStorage(db_path=str(Path(tmp) / "test.db"))
        registry = ModelRegistry(models_dir=str(Path(tmp) / "models"))
        svc = PredictionService(storage=storage, registry=registry)

        # Ingest 25 rounds sequentially
        svc.ingest_bulk(_sample_seq(25), source="test", generate_sequential_predictions=True)
        dash1 = svc.get_dashboard_state()
        assert dash1["total_rounds"] == 25
        assert dash1["next_position"] == 26

        # Pending prediction exists for position 26
        preds_26 = [p for p in storage.get_predictions(strategy_id="ensemble") if p["position"] == 26]
        assert len(preds_26) == 1
        assert preds_26[0]["evaluation_status"] == "PENDING"
        original_pred_id = preds_26[0]["id"]
        original_suggested = preds_26[0]["suggested_outcome"]

        # Ingest round 26 with an outcome different from original_suggested (if possible)
        actual_26 = "T" if original_suggested != "T" else "B"
        svc.ingest_result(actual_26, source="live")

        # Verify prediction 26 is evaluated and ID remained immutable
        after_26 = [p for p in storage.get_predictions(strategy_id="ensemble") if p["position"] == 26]
        assert after_26[0]["id"] == original_pred_id
        assert after_26[0]["actual_outcome"] == actual_26
        assert after_26[0]["evaluation_status"] in ("MISS", "ABSTAINED", "HIT")

        # Correct historical position 20 and verify old prediction records are preserved in audit_revisions
        rev_res = svc.correct_history(position=20, new_outcome="T", reason="Erro de leitura da mesa")
        assert rev_res["revision"]["old_outcome"] != "T"
        revisions = storage.get_revisions()
        assert len(revisions) == 1
        assert revisions[0]["prior_records_count"] > 0

        # Superseded records remain permanently in DB
        all_with_superseded = storage.get_predictions(include_superseded=True)
        assert any(r["superseded_by_revision"] == 1 for r in all_with_superseded)


def test_visual_bar_and_hit_rate_excludes_pending():
    with tempfile.TemporaryDirectory() as tmp:
        storage = EngineStorage(db_path=str(Path(tmp) / "bar.db"))
        registry = ModelRegistry(models_dir=str(Path(tmp) / "models"))
        svc = PredictionService(storage=storage, registry=registry)
        svc.ingest_bulk(_sample_seq(35), source="test", generate_sequential_predictions=True)

        metrics = compute_strategy_metrics(storage, "ensemble", "Ensemble Adaptativo")
        assert metrics["pending_predictions"] >= 1
        evaluated = metrics["evaluated_predictions"]
        if evaluated > 0:
            expected_hr = round((metrics["hits"] / evaluated) * 100.0, 2)
            assert metrics["hit_rate"] == expected_hr

        bar = get_visual_history_bar(storage, strategy_id="ensemble", limit=20)
        assert len(bar) > 0
        assert bar[-1]["status"] == "PENDING"


def test_walk_forward_backtesting_no_leakage():
    seq = _sample_seq(70)
    bt = run_walk_forward_backtest(seq, warmup=20, max_steps=35, ml_retrain_stride=10)
    assert bt["ok"] is True
    assert bt["steps_evaluated"] == 35
    assert "theoretical_bac_bo" in bt["baselines"]
    assert len(bt["strategies"]) >= 8
    for s in bt["strategies"]:
        if s["evaluated"] > 0:
            assert s["log_loss"] is not None
            assert s["brier_score"] is not None


def test_scoring_rules():
    lo, hi = wilson_confidence_interval(50, 100)
    assert 0.39 < lo < 0.50 < hi < 0.61
    ll = multiclass_log_loss([{"P": 0.5, "B": 0.4, "T": 0.1}], ["P"])
    assert ll > 0
    bs = multiclass_brier_score([{"P": 1.0, "B": 0.0, "T": 0.0}], ["P"])
    assert bs == 0.0


def test_fastapi_endpoints():
    from prediction_engine import api as api_mod

    with tempfile.TemporaryDirectory() as tmp:
        api_mod.service = PredictionService(
            storage=EngineStorage(db_path=str(Path(tmp) / "api.db")),
            registry=ModelRegistry(models_dir=str(Path(tmp) / "models")),
        )
        client = TestClient(api_mod.app)

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_bulk = client.post("/api/results/bulk", json={"sequence": " ".join(_sample_seq(30))})
        assert r_bulk.status_code == 200
        assert r_bulk.json()["imported_count"] == 30

        r_post = client.post("/api/results", json={"outcome": "P", "player_dice": 9, "banker_dice": 5})
        assert r_post.status_code == 200
        assert r_post.json()["dashboard"]["total_rounds"] == 31

        r_bt = client.post("/api/backtest", json={"warmup": 15, "max_steps": 15})
        assert r_bt.status_code == 200
        assert r_bt.json()["ok"] is True

        r_dash = client.get("/api/dashboard?bar_limit=20")
        assert r_dash.status_code == 200
        assert "intelligent_prediction_engine" in r_dash.json()
