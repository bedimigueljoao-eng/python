"""
Core Real-Time Orchestration Service.
Coordinates the 12-step automatic prediction pipeline on every incoming result,
manages immutable prediction records, auditable corrections, and dashboard state.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence

from . import __version__ as ENGINE_VERSION
from .backtesting import run_walk_forward_backtest
from .data_processor import (
    NO_SUGGESTION,
    OUTCOMES,
    SCREENSHOT_BAC_BO_SAMPLE,
    THEORETICAL_PROBS,
    EngineStorage,
    StrategyResult,
    normalize_outcome,
    parse_bulk_outcomes,
)
from .ensemble_engine import DEFAULT_STRATEGY_WEIGHTS, combine_ensemble, update_adaptive_weights
from .frequency_analysis import analyze_historical_frequency, analyze_moving_frequency
from .machine_learning import run_ml_strategies
from .markov_models import analyze_markov_models, analyze_patterns_and_transitions
from .model_registry import ModelRegistry
from .performance_tracker import (
    compute_strategy_metrics,
    get_accuracy_evolution_series,
    get_visual_history_bar,
)
from .sequence_analysis import analyze_sequences
from .statistical_tests import analyze_statistical_tests

STRATEGY_CATALOG: List[tuple[str, str]] = [
    ("ensemble", "Ensemble Adaptativo"),
    ("historical_frequency", "Frequência Histórica"),
    ("moving_frequency", "Frequência Móvel"),
    ("sequence_analysis", "Análise de Sequências"),
    ("markov_chain", "Cadeias de Markov"),
    ("pattern_transition", "Padrões e Transições"),
    ("statistical_tests", "Análise Estatística"),
    ("logistic_regression", "Regressão Logística"),
    ("random_forest", "Random Forest"),
    ("gradient_boosting", "Gradient Boosting"),
    ("stat_feature_classifier", "Classificador Estatístico"),
    ("ml_ensemble", "Ensemble ML"),
]


class PredictionService:
    def __init__(
        self,
        storage: Optional[EngineStorage] = None,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        self.storage = storage or EngineStorage()
        self.registry = registry or ModelRegistry()
        self._lock = threading.RLock()
        self._last_strategy_results: List[StrategyResult] = []
        self._last_ensemble: Optional[Dict[str, Any]] = None
        # Ensure prediction exists for the next position on startup if history already exists
        self._refresh_analysis_and_register_pending(save_pending=True)

    def _compute_all_strategy_metrics(self) -> Dict[str, Dict[str, Any]]:
        metrics: Dict[str, Dict[str, Any]] = {}
        for sid, sname in STRATEGY_CATALOG:
            metrics[sid] = compute_strategy_metrics(self.storage, sid, sname)
        return metrics

    def _execute_all_strategies(
        self,
        history: Sequence[str],
        metrics_map: Dict[str, Dict[str, Any]],
        skip_heavy_ml_oos: bool = False,
    ) -> List[StrategyResult]:
        results: List[StrategyResult] = [
            analyze_historical_frequency(history, metrics_map.get("historical_frequency")),
            analyze_moving_frequency(history, metrics_map.get("moving_frequency")),
            analyze_sequences(history, metrics_map.get("sequence_analysis")),
            analyze_markov_models(history, metrics_map.get("markov_chain")),
            analyze_patterns_and_transitions(history, metrics_map.get("pattern_transition")),
            analyze_statistical_tests(history, metrics_map.get("statistical_tests")),
        ]
        ml_results = run_ml_strategies(
            history,
            registry=self.registry if not skip_heavy_ml_oos else None,
            historical_metrics_map=metrics_map,
            skip_heavy_oos=skip_heavy_ml_oos,
        )
        results.extend(ml_results)
        return results

    def _refresh_analysis_and_register_pending(
        self, save_pending: bool = True, skip_heavy_ml_oos: bool = False
    ) -> Dict[str, Any]:
        """Run steps 7–11: update adaptive state, run all strategies, update ensemble, persist next pending prediction."""
        history = self.storage.get_outcomes_list()
        next_pos = len(history) + 1
        metrics_map = self._compute_all_strategy_metrics()

        prev_weights = self.storage.get_adaptive_weights() or dict(DEFAULT_STRATEGY_WEIGHTS)
        adaptive_state = update_adaptive_weights(metrics_map, prev_weights)
        self.storage.save_adaptive_weights(adaptive_state["weights"])

        strategy_results = self._execute_all_strategies(
            history, metrics_map, skip_heavy_ml_oos=skip_heavy_ml_oos
        )
        ensemble_output = combine_ensemble(
            strategy_results,
            metrics_map,
            adaptive_state,
            total_rounds=len(history),
        )

        # Save immutable pending predictions for next_pos (if history non-empty)
        if save_pending and len(history) > 0:
            snapshot = {
                r.model_id: {
                    "prediction": r.prediction,
                    "probabilities": r.probabilities,
                    "confidence": r.statistical_confidence,
                    "sufficient": r.sufficient_evidence,
                }
                for r in strategy_results
            }
            for r in strategy_results:
                self.storage.save_prediction(
                    position=next_pos,
                    model_version=ENGINE_VERSION,
                    strategy_id=r.model_id,
                    strategy_name=r.model_name,
                    suggested_outcome=r.prediction,
                    probabilities=r.probabilities,
                    confidence=r.statistical_confidence,
                    confidence_label=r.confidence_label,
                    sufficient_evidence=r.sufficient_evidence,
                    strategies_snapshot={"self": snapshot[r.model_id]},
                )

            self.storage.save_prediction(
                position=next_pos,
                model_version=ENGINE_VERSION,
                strategy_id="ensemble",
                strategy_name="Ensemble Adaptativo",
                suggested_outcome=ensemble_output["suggestion"],
                probabilities=ensemble_output["probabilities"],
                confidence=ensemble_output["statistical_confidence"],
                confidence_label=ensemble_output["confidence_label"],
                sufficient_evidence=ensemble_output["suggestion"] != NO_SUGGESTION,
                strategies_snapshot=snapshot,
            )

        self._last_strategy_results = strategy_results
        self._last_ensemble = ensemble_output
        return ensemble_output

    def ingest_result(
        self,
        outcome: str,
        player_dice: Optional[int] = None,
        banker_dice: Optional[int] = None,
        source: str = "manual",
        skip_heavy_ml_oos: bool = False,
    ) -> Dict[str, Any]:
        """
        Real-Time 12-Step Pipeline on every new result:
        1. Receive result -> 2. Validate -> 3. Persist round -> 4. Find pending prediction ->
        5. Compare vs actual -> 6. Record Hit/Miss -> 7. Update performance metrics ->
        8. Update statistical windows -> 9. Run all strategies -> 10. Update ensemble ->
        11. Generate & save next prediction -> 12. Return updated dashboard state.
        """
        with self._lock:
            norm = normalize_outcome(outcome)
            round_row = self.storage.append_round(
                norm, player_dice=player_dice, banker_dice=banker_dice, source=source
            )
            pos = int(round_row["position"])
            evaluated = self.storage.evaluate_pending_for_position(pos, norm)
            self._refresh_analysis_and_register_pending(
                save_pending=True, skip_heavy_ml_oos=skip_heavy_ml_oos
            )
            return {
                "ingested_round": round_row,
                "evaluated_predictions_count": len(evaluated),
                "dashboard": self.get_dashboard_state(),
            }

    def ingest_bulk(
        self,
        raw_text_or_list: str | Sequence[str],
        source: str = "import",
        generate_sequential_predictions: bool = True,
    ) -> Dict[str, Any]:
        """
        Import multiple results cleanly. When `generate_sequential_predictions=True`,
        simulates real-time step-by-step causal prediction & evaluation for imported rounds
        so hit/miss counters and the visual sequence bar reflect real out-of-sample history.
        """
        with self._lock:
            outcomes = (
                parse_bulk_outcomes(raw_text_or_list)
                if isinstance(raw_text_or_list, str)
                else [normalize_outcome(x) for x in raw_text_or_list]
            )
            total_to_import = len(outcomes)
            if total_to_import == 0:
                raise ValueError("Nenhum resultado válido fornecido para importação.")

            for idx, outcome in enumerate(outcomes):
                is_last = idx == total_to_import - 1
                round_row = self.storage.append_round(outcome, source=source)
                pos = int(round_row["position"])
                self.storage.evaluate_pending_for_position(pos, outcome)
                if generate_sequential_predictions:
                    # Only run full ML OOS check on the final round or every 10 rounds for responsiveness
                    fast_mode = not is_last and (idx % 10 != 0)
                    self._refresh_analysis_and_register_pending(
                        save_pending=True, skip_heavy_ml_oos=fast_mode
                    )

            if not generate_sequential_predictions:
                self._refresh_analysis_and_register_pending(save_pending=True)

            return {
                "imported_count": total_to_import,
                "dashboard": self.get_dashboard_state(),
            }

    def import_screenshot_sample(self) -> Dict[str, Any]:
        """Clear current session and import the real Bead Road sequence observed in the Bac Bo screenshot."""
        with self._lock:
            self.storage.clear_all()
            self.registry.clear()
            return self.ingest_bulk(
                SCREENSHOT_BAC_BO_SAMPLE,
                source="bac_bo_screenshot_sample",
                generate_sequential_predictions=True,
            )

    def correct_history(self, position: int, new_outcome: str, reason: str) -> Dict[str, Any]:
        """
        Correct a historical result with full audit preservation and causal re-evaluation
        from the corrected position onward.
        """
        with self._lock:
            rev = self.storage.correct_round_outcome(position, new_outcome, reason)
            # Re-evaluate causally from position onward?
            # Actually preserve already-done evaluations prior to `position`, and re-run sequential
            # causal evaluation for positions >= `position` using updated rounds so audit stays coherent.
            all_rounds = self.storage.get_rounds()
            affected_rounds = [r for r in all_rounds if int(r["position"]) >= position]

            # Build prefix up to position - 1, then step forward cleanly
            for r in affected_rounds:
                pos = int(r["position"])
                # Predict for `pos` using only rounds < pos if pos > 1
                if pos > 1:
                    prefix = [str(x["outcome"]) for x in all_rounds if int(x["position"]) < pos]
                    metrics_map = self._compute_all_strategy_metrics()
                    prev_w = self.storage.get_adaptive_weights() or dict(DEFAULT_STRATEGY_WEIGHTS)
                    adaptive_state = update_adaptive_weights(metrics_map, prev_w)
                    s_res = self._execute_all_strategies(prefix, metrics_map, skip_heavy_ml_oos=True)
                    ens = combine_ensemble(s_res, metrics_map, adaptive_state, len(prefix))
                    snapshot = {
                        sr.model_id: {
                            "prediction": sr.prediction,
                            "probabilities": sr.probabilities,
                            "confidence": sr.statistical_confidence,
                            "sufficient": sr.sufficient_evidence,
                        }
                        for sr in s_res
                    }
                    for sr in s_res:
                        self.storage.save_prediction(
                            position=pos,
                            model_version=f"{ENGINE_VERSION}-reeval",
                            strategy_id=sr.model_id,
                            strategy_name=sr.model_name,
                            suggested_outcome=sr.prediction,
                            probabilities=sr.probabilities,
                            confidence=sr.statistical_confidence,
                            confidence_label=sr.confidence_label,
                            sufficient_evidence=sr.sufficient_evidence,
                            strategies_snapshot={"self": snapshot[sr.model_id]},
                        )
                    self.storage.save_prediction(
                        position=pos,
                        model_version=f"{ENGINE_VERSION}-reeval",
                        strategy_id="ensemble",
                        strategy_name="Ensemble Adaptativo",
                        suggested_outcome=ens["suggestion"],
                        probabilities=ens["probabilities"],
                        confidence=ens["statistical_confidence"],
                        confidence_label=ens["confidence_label"],
                        sufficient_evidence=ens["suggestion"] != NO_SUGGESTION,
                        strategies_snapshot=snapshot,
                    )
                    self.storage.evaluate_pending_for_position(pos, str(r["outcome"]))

            # Finally refresh prediction for next_position
            self._refresh_analysis_and_register_pending(save_pending=True)
            return {
                "revision": rev,
                "dashboard": self.get_dashboard_state(),
            }

    def reset_session(self) -> Dict[str, Any]:
        with self._lock:
            self.storage.clear_all()
            self.registry.clear()
            self._refresh_analysis_and_register_pending(save_pending=False)
            return self.get_dashboard_state()

    def run_backtest(self, warmup: int = 25, max_steps: int = 120) -> Dict[str, Any]:
        history = self.storage.get_outcomes_list()
        return run_walk_forward_backtest(history, warmup=warmup, max_steps=max_steps)

    def get_dashboard_state(self, bar_limit: int = 100) -> Dict[str, Any]:
        with self._lock:
            rounds = self.storage.get_rounds()
            history = [str(r["outcome"]) for r in rounds]
            n = len(history)
            metrics_map = self._compute_all_strategy_metrics()

            if self._last_ensemble is None or len(self._last_strategy_results) == 0:
                self._refresh_analysis_and_register_pending(save_pending=False)

            ensemble = self._last_ensemble or {}
            strategy_results = self._last_strategy_results

            # Format comparative strategy table
            strategy_table = []
            for sid, sname in STRATEGY_CATALOG:
                m = metrics_map[sid]
                strategy_table.append(m)

            # Visual bar & charts
            visual_bar = get_visual_history_bar(self.storage, strategy_id="ensemble", limit=bar_limit)
            evolution_series = get_accuracy_evolution_series(self.storage, strategy_id="ensemble")

            # Recent immutable audit log
            audit_predictions = self.storage.get_predictions(include_superseded=True, limit=120)
            revisions = self.storage.get_revisions()

            # Overall category distribution
            counts = {k: sum(1 for x in history if x == k) for k in OUTCOMES}
            dist_pct = {
                k: round((counts[k] / n) * 100.0, 2) if n > 0 else round(THEORETICAL_PROBS[k] * 100.0, 2)
                for k in OUTCOMES
            }

            return {
                "engine_version": ENGINE_VERSION,
                "next_position": n + 1,
                "total_rounds": n,
                "last_round": rounds[-1] if rounds else None,
                "distribution": {
                    "counts": counts,
                    "percent": dist_pct,
                    "theoretical_percent": {
                        k: round(THEORETICAL_PROBS[k] * 100.0, 2) for k in OUTCOMES
                    },
                },
                "rounds": rounds[-180:],  # Latest 180 rounds for Bead Road & History
                "intelligent_prediction_engine": ensemble,
                "ensemble_performance": metrics_map["ensemble"],
                "visual_history_bar": visual_bar,
                "accuracy_evolution": evolution_series,
                "strategies_comparison": strategy_table,
                "strategy_diagnostics": [r.to_dict() for r in strategy_results],
                "audit_predictions": audit_predictions,
                "audit_revisions": revisions,
                "model_registry": self.registry.get_manifest(),
            }
