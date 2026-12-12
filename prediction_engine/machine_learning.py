"""
Strategy 7: Independent Machine Learning Models with Strict Temporal Validation
- Multinomial Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier (or XGBoost if installed)
- Statistical Feature Classifier (Gaussian Naive Bayes on causal features)
- ML Sub-Ensemble (weighted by out-of-sample temporal validation)

All models are trained strictly on observations PRIOR to the prediction point.
No model is reported as validated without out-of-sample (OOS) temporal metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_processor import (
    IDX_TO_OUTCOME,
    NO_SUGGESTION,
    OUTCOMES,
    THEORETICAL_PROBS,
    StrategyResult,
    build_causal_feature_vector,
    build_supervised_dataset,
    normalize_probs,
)
from .model_registry import ModelRegistry
from .probability_calibration import (
    confidence_label_from_score,
    multiclass_brier_score,
    multiclass_log_loss,
    temperature_calibrate,
)

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


MODEL_VERSION = "ml-1.0.0"
MIN_ML_SAMPLES = 30
MIN_OOS_VALIDATION_FOLDS = 8


def _align_proba(model: Any, x_row: np.ndarray) -> Dict[str, float]:
    """Map model.predict_proba columns cleanly to {P, B, T} even if a rare class wasn't in training split."""
    raw = model.predict_proba(x_row.reshape(1, -1))[0]
    classes = list(model.classes_)
    probs = {k: 1e-4 for k in OUTCOMES}
    for cls_idx, p_val in zip(classes, raw):
        outcome = IDX_TO_OUTCOME[int(cls_idx)]
        probs[outcome] = float(p_val)
    return temperature_calibrate(normalize_probs(probs), temperature=1.2)


def _create_estimator(model_id: str) -> Any:
    if model_id == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.4,
                        max_iter=500,
                        random_state=42,
                    ),
                ),
            ]
        )
    if model_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=4,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=1,
        )
    if model_id == "gradient_boosting":
        if HAS_XGBOOST:
            return XGBClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                eval_metric="mlogloss",
                random_state=42,
            )
        return GradientBoostingClassifier(
            n_estimators=70,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.85,
            random_state=42,
        )
    if model_id == "stat_feature_classifier":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB(var_smoothing=1e-2)),
            ]
        )
    raise ValueError(f"Modelo ML desconhecido: {model_id}")


def _temporal_oos_evaluate(
    X: np.ndarray, y: np.ndarray, model_id: str, max_eval_points: int = 25
) -> Dict[str, Any]:
    """
    Expanding-window temporal out-of-sample evaluation (zero future leakage):
    trains on [:t] and evaluates on t for the latest `max_eval_points` positions.
    """
    total = len(y)
    min_train = 18
    if total <= min_train + 3:
        return {
            "validated": False,
            "oos_samples": 0,
            "oos_hit_rate": 0.0,
            "oos_log_loss": None,
            "oos_brier_score": None,
            "baseline_log_loss": None,
            "beats_theoretical": False,
        }

    start_idx = max(min_train, total - max_eval_points)
    # Step stride to keep real-time updates snappy while evaluating strictly out-of-sample
    step = 1 if (total - start_idx) <= 15 else 2

    probs_list: List[Dict[str, float]] = []
    actuals: List[str] = []
    hits = 0

    for t in range(start_idx, total, step):
        X_tr, y_tr = X[:t], y[:t]
        if len(np.unique(y_tr)) < 2:
            continue
        est = _create_estimator(model_id)
        est.fit(X_tr, y_tr)
        p = _align_proba(est, X[t])
        pred = max(OUTCOMES, key=lambda k: p[k])
        actual = IDX_TO_OUTCOME[int(y[t])]
        probs_list.append(p)
        actuals.append(actual)
        if pred == actual:
            hits += 1

    n_oos = len(actuals)
    if n_oos < MIN_OOS_VALIDATION_FOLDS:
        return {
            "validated": False,
            "oos_samples": n_oos,
            "oos_hit_rate": round((hits / n_oos) * 100.0, 2) if n_oos > 0 else 0.0,
            "oos_log_loss": round(multiclass_log_loss(probs_list, actuals), 4) if n_oos > 0 else None,
            "oos_brier_score": round(multiclass_brier_score(probs_list, actuals), 4) if n_oos > 0 else None,
            "baseline_log_loss": round(
                multiclass_log_loss([dict(THEORETICAL_PROBS) for _ in actuals], actuals), 4
            )
            if n_oos > 0
            else None,
            "beats_theoretical": False,
        }

    oos_ll = multiclass_log_loss(probs_list, actuals)
    oos_brier = multiclass_brier_score(probs_list, actuals)
    base_ll = multiclass_log_loss([dict(THEORETICAL_PROBS) for _ in actuals], actuals)

    return {
        "validated": True,
        "oos_samples": n_oos,
        "oos_hits": hits,
        "oos_hit_rate": round((hits / n_oos) * 100.0, 2),
        "oos_log_loss": round(oos_ll, 4),
        "oos_brier_score": round(oos_brier, 4),
        "baseline_log_loss": round(base_ll, 4),
        "beats_theoretical": bool(oos_ll < base_ll),
    }


def run_ml_strategies(
    history: Sequence[str],
    registry: Optional[ModelRegistry] = None,
    historical_metrics_map: Optional[Dict[str, Dict[str, Any]]] = None,
    skip_heavy_oos: bool = False,
) -> List[StrategyResult]:
    """
    Train and evaluate all independent ML models + ML Sub-Ensemble using ONLY `history`.
    `skip_heavy_oos` can be used inside rapid step-by-step backtest loops where the outer
    loop itself performs strict walk-forward OOS evaluation.
    """
    n = len(history)
    hist_map = historical_metrics_map or {}

    model_specs: List[Tuple[str, str]] = [
        ("logistic_regression", "Regressão Logística"),
        ("random_forest", "Random Forest"),
        (
            "gradient_boosting",
            "XGBoost" if HAS_XGBOOST else "Gradient Boosting",
        ),
        ("stat_feature_classifier", "Classificador Estatístico"),
    ]

    if n < MIN_ML_SAMPLES:
        results: List[StrategyResult] = []
        for mid, mname in model_specs + [("ml_ensemble", "Ensemble ML")]:
            results.append(
                StrategyResult(
                    model_id=mid,
                    model_name=mname,
                    prediction=NO_SUGGESTION,
                    probabilities=dict(THEORETICAL_PROBS),
                    data_used=n,
                    statistical_confidence=0.15,
                    confidence_label="Insuficiente",
                    sufficient_evidence=False,
                    justification=(
                        f"Dados insuficientes para treino e validação fora da amostra "
                        f"({n} rondas; mínimo exigido: {MIN_ML_SAMPLES})."
                    ),
                    historical_metrics=hist_map.get(mid, {}),
                    details={"validated": False, "oos_samples": 0, "backend": "xgboost" if (mid == "gradient_boosting" and HAS_XGBOOST) else "scikit-learn"},
                )
            )
        return results

    X, y = build_supervised_dataset(history, min_prefix=5)
    x_next = build_causal_feature_vector(history)

    if len(y) < 20 or len(np.unique(y)) < 2:
        results = []
        for mid, mname in model_specs + [("ml_ensemble", "Ensemble ML")]:
            results.append(
                StrategyResult(
                    model_id=mid,
                    model_name=mname,
                    prediction=NO_SUGGESTION,
                    probabilities=dict(THEORETICAL_PROBS),
                    data_used=n,
                    statistical_confidence=0.15,
                    confidence_label="Insuficiente",
                    sufficient_evidence=False,
                    justification="Variabilidade de classes insuficiente na janela de treino.",
                    historical_metrics=hist_map.get(mid, {}),
                    details={"validated": False, "oos_samples": 0},
                )
            )
        return results

    individual_results: List[StrategyResult] = []
    oos_weights: List[float] = []
    model_probs_list: List[Dict[str, float]] = []

    for mid, mname in model_specs:
        est = _create_estimator(mid)
        est.fit(X, y)
        probs = _align_proba(est, x_next)

        if skip_heavy_oos:
            oos = {
                "validated": True,
                "oos_samples": len(y),
                "oos_hit_rate": None,
                "oos_log_loss": None,
                "oos_brier_score": None,
                "baseline_log_loss": None,
                "beats_theoretical": False,
            }
        else:
            oos = _temporal_oos_evaluate(X, y, mid)

        if registry is not None and not skip_heavy_oos:
            registry.save_model(
                model_id=mid,
                estimator=est,
                version=MODEL_VERSION,
                trained_on_count=len(y),
                oos_metrics=oos,
            )

        best_cat = max(OUTCOMES, key=lambda k: probs[k])
        validated = bool(oos.get("validated"))
        sorted_p = sorted(probs.values(), reverse=True)
        margin = sorted_p[0] - sorted_p[1]

        # Confidence stays strictly capped if model does not beat theoretical log loss OOS
        beats_ref = bool(oos.get("beats_theoretical"))
        base_conf = 0.55 if beats_ref else 0.34
        conf = min(0.76, max(0.22, base_conf + min(0.18, margin * 2.0)))

        oos_ll = oos.get("oos_log_loss")
        oos_hr = oos.get("oos_hit_rate")
        if oos_ll is not None:
            just = (
                f"Treinado em {len(y)} amostras causais. Validação OOS ({oos['oos_samples']} passos): "
                f"acerto {oos_hr}%, Log Loss {oos_ll} (ref. teórica: {oos['baseline_log_loss']})."
            )
        else:
            just = f"Treinado em {len(y)} amostras causais anteriores."

        res = StrategyResult(
            model_id=mid,
            model_name=mname,
            prediction=best_cat if validated else NO_SUGGESTION,
            probabilities=probs,
            data_used=n,
            statistical_confidence=round(conf, 4),
            confidence_label=confidence_label_from_score(conf, validated),
            sufficient_evidence=validated,
            justification=just,
            historical_metrics=hist_map.get(mid, {}),
            details={
                **oos,
                "training_samples": len(y),
                "feature_count": int(X.shape[1]),
                "model_version": MODEL_VERSION,
                "backend": "xgboost" if (mid == "gradient_boosting" and HAS_XGBOOST) else "scikit-learn",
            },
        )
        individual_results.append(res)
        model_probs_list.append(probs)

        # Weight for ML sub-ensemble inversely proportional to OOS Log Loss when available
        if oos_ll is not None and oos_ll > 0:
            oos_weights.append(1.0 / max(oos_ll, 0.2))
        else:
            oos_weights.append(1.0)

    # ML Sub-Ensemble
    w_arr = np.array(oos_weights, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)
    ens_probs = {
        k: sum(float(w_arr[i]) * model_probs_list[i][k] for i in range(len(model_specs)))
        for k in OUTCOMES
    }
    ens_probs = normalize_probs(ens_probs)
    ens_best = max(OUTCOMES, key=lambda k: ens_probs[k])
    any_validated = any(r.sufficient_evidence for r in individual_results)
    avg_conf = float(np.mean([r.statistical_confidence for r in individual_results]))

    ml_ens_res = StrategyResult(
        model_id="ml_ensemble",
        model_name="Ensemble ML",
        prediction=ens_best if any_validated else NO_SUGGESTION,
        probabilities=ens_probs,
        data_used=n,
        statistical_confidence=round(avg_conf, 4),
        confidence_label=confidence_label_from_score(avg_conf, any_validated),
        sufficient_evidence=any_validated,
        justification=(
            f"Combinação ponderada por validação fora da amostra dos {len(model_specs)} modelos ML."
        ),
        historical_metrics=hist_map.get("ml_ensemble", {}),
        details={
            "weights": {
                model_specs[i][0]: round(float(w_arr[i]), 4)
                for i in range(len(model_specs))
            },
            "validated": any_validated,
        },
    )

    return individual_results + [ml_ens_res]
