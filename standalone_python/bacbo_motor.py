#!/usr/bin/env python3
"""
Bac Bo Quant Lab — Motor Inteligente de Análise e Previsão (100% Python Puro)
------------------------------------------------------------------------------
Este ficheiro é totalmente autónomo e utiliza EXCLUSIVAMENTE a biblioteca padrão
do Python 3.8+ (zero dependências externas, sem necessidade de pip install).

Como executar no computador:
    python bacbo_motor.py          (abre o painel Web local em http://127.0.0.1:8080)
    python bacbo_motor.py --cli    (modo interativo no terminal)
    python bacbo_motor.py --port 9000
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import uuid
import webbrowser

ENGINE_VERSION = "1.0.0-stdlib"
OUTCOMES: Tuple[str, str, str] = ("P", "B", "T")
OUTCOME_TO_IDX: Dict[str, int] = {"P": 0, "B": 1, "T": 2}
IDX_TO_OUTCOME: Dict[int, str] = {0: "P", 1: "B", 2: "T"}
NO_SUGGESTION = "SEM SUGESTÃO CONFIÁVEL"

# Probabilidades teóricas exatas do Bac Bo (2d6 Jogador vs 2d6 Banca)
THEORETICAL_PROBS: Dict[str, float] = {
    "P": 575.0 / 1296.0,
    "B": 575.0 / 1296.0,
    "T": 146.0 / 1296.0,
}

# Sequência extraída do Bead Road da captura Bac Bo Ao Vivo (importação opcional)
SCREENSHOT_BAC_BO_SAMPLE: List[str] = [
    "P", "P", "P", "T", "B", "B",
    "B", "B", "B", "T", "B", "B",
    "P", "B", "B", "P", "B", "B",
    "P", "P", "P", "B", "P", "P",
    "P", "T", "T", "T", "P", "B",
    "P", "P", "B", "B", "P", "P",
    "B", "P", "P", "B", "B", "B",
    "T", "P", "P", "B", "P", "B",
    "P", "P", "P", "B", "T", "B",
    "P", "P", "P", "B", "B", "P",
    "P", "B", "P", "P", "T", "B",
    "P", "P", "P", "P", "T", "P",
    "P", "P", "T", "B", "B", "P",
    "B", "P", "P", "P", "B", "P",
    "B", "B", "B", "B", "B", "T",
    "B", "B", "B", "P", "P", "P",
    "B", "T", "B", "P", "B", "P",
    "B", "B", "P", "P", "B", "P",
    "P", "B", "P", "P", "T", "P",
]

_ALIAS_MAP: Dict[str, str] = {
    "P": "P", "PLAYER": "P", "JOGADOR": "P", "J": "P", "BLUE": "P", "AZUL": "P",
    "B": "B", "BANKER": "B", "BANCA": "B", "RED": "B", "VERMELHO": "B", "V": "B",
    "T": "T", "TIE": "T", "EMPATE": "T", "E": "T", "YELLOW": "T", "GOLD": "T",
}

DEFAULT_WEIGHTS: Dict[str, float] = {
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

STRATEGY_CATALOG: List[Tuple[str, str]] = [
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


# ==============================================================================
# UTILITÁRIOS MATEMÁTICOS E ESTATÍSTICOS (100% STDLIB)
# ==============================================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_outcome(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Resultado inválido: {raw!r}")
    token = raw.strip().upper()
    if token in _ALIAS_MAP:
        return _ALIAS_MAP[token]
    raise ValueError(f"Resultado não reconhecido '{raw}'. Use P, B ou T.")


def parse_bulk_outcomes(raw_text: str) -> List[str]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Texto vazio.")
    stripped = raw_text.strip()
    compact = re.sub(r"[\s,;|\n\r\t]+", "", stripped).upper()
    if compact and all(c in ("P", "B", "T") for c in compact) and len(compact) > 1 and not any(
        sep in stripped for sep in (",", ";", " ", "\n", "|")
    ):
        return list(compact)
    tokens = [t for t in re.split(r"[\s,;|\n\r\t]+", stripped) if t.strip()]
    return [normalize_outcome(t) for t in tokens]


def normalize_probs(probs: Dict[str, float]) -> Dict[str, float]:
    cleaned = {k: max(float(probs.get(k, 0.0)), 1e-9) for k in OUTCOMES}
    tot = sum(cleaned.values())
    if tot <= 0:
        return dict(THEORETICAL_PROBS)
    return {k: round(cleaned[k] / tot, 6) for k in OUTCOMES}


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _gamma_inc_q(a: float, x: float) -> float:
    """Função gama incompleta regularizada superior Q(a, x) para p-valor do Qui-quadrado."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    if x < a + 1.0:
        # Série de potências para P(a, x), retorna 1 - P
        ap = a
        total = 1.0 / a
        delta = total
        for _ in range(200):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-12:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    # Fração contínua modificada de Lentz para Q(a, x)
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def chi2_sf(stat: float, df: int) -> float:
    if df <= 0 or stat <= 0.0:
        return 1.0
    return _gamma_inc_q(df / 2.0, stat / 2.0)


def binom_sf_greater(k: int, n: int, p: float) -> float:
    """P(X >= k) para X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        log_pmf = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_pmf)
    return min(1.0, max(0.0, total))


def wilson_ci(hits: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    hw = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - hw), min(1.0, center + hw))


def multiclass_log_loss(probs_list: Sequence[Dict[str, float]], actuals: Sequence[str]) -> float:
    if not probs_list or not actuals:
        return 0.0
    eps = 1e-12
    vals = [-math.log(max(min(float(p.get(a, eps)), 1.0 - eps), eps)) for p, a in zip(probs_list, actuals)]
    return sum(vals) / len(vals)


def multiclass_brier_score(probs_list: Sequence[Dict[str, float]], actuals: Sequence[str]) -> float:
    if not probs_list or not actuals:
        return 0.0
    vals = [
        sum((float(p.get(k, 0.0)) - (1.0 if k == a else 0.0)) ** 2 for k in OUTCOMES)
        for p, a in zip(probs_list, actuals)
    ]
    return sum(vals) / len(vals)


def shrink_to_theoretical(emp: Dict[str, float], sample_size: int, prior_strength: float = 30.0) -> Dict[str, float]:
    n = max(float(sample_size), 0.0)
    w = n / (n + prior_strength) if (n + prior_strength) > 0 else 0.0
    return normalize_probs({
        k: w * float(emp.get(k, THEORETICAL_PROBS[k])) + (1.0 - w) * THEORETICAL_PROBS[k]
        for k in OUTCOMES
    })


def temperature_calibrate(probs: Dict[str, float], temperature: float = 1.15) -> Dict[str, float]:
    t = max(float(temperature), 0.1)
    logits = {k: math.log(max(float(probs.get(k, 1e-6)), 1e-6)) / t for k in OUTCOMES}
    m = max(logits.values())
    return normalize_probs({k: math.exp(logits[k] - m) for k in OUTCOMES})


def confidence_label(score: float, sufficient: bool) -> str:
    if not sufficient:
        return "Insuficiente"
    if score >= 0.72:
        return "Elevada"
    if score >= 0.48:
        return "Moderada"
    return "Baixa"


@dataclass
class StrategyResult:
    model_id: str
    model_name: str
    prediction: str
    probabilities: Dict[str, float]
    data_used: int
    statistical_confidence: float
    confidence_label: str
    sufficient_evidence: bool
    justification: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# VARIÁVEIS CAUSAIS (ZERO DATA LEAKAGE) E PERSISTÊNCIA SQLITE
# ==============================================================================

def build_causal_features(history: Sequence[str]) -> List[float]:
    n = len(history)
    if n == 0:
        return [0.0] * 24

    arr = [OUTCOME_TO_IDX[x] for x in history]

    def freqs(sub: Sequence[int]) -> List[float]:
        cnt = [0.0, 0.0, 0.0]
        for v in sub:
            cnt[v] += 1.0
        ln = max(len(sub), 1)
        return [c / ln for c in cnt]

    full_f = freqs(arr)
    f5 = freqs(arr[-5:])
    f10 = freqs(arr[-10:])
    f20 = freqs(arr[-20:])
    f50 = freqs(arr[-50:])

    last1 = arr[-1]
    last_oh = [1.0 if last1 == i else 0.0 for i in range(3)]

    streak = 1
    for i in range(n - 2, -1, -1):
        if arr[i] == last1:
            streak += 1
        else:
            break
    streak_norm = min(streak, 12) / 12.0

    def alt_rate(w: int) -> float:
        sub = arr[-w:]
        if len(sub) < 2:
            return 0.5
        return sum(1 for i in range(1, len(sub)) if sub[i] != sub[i - 1]) / (len(sub) - 1)

    trans = [1.0, 1.0, 1.0]
    for i in range(n - 1):
        if arr[i] == last1:
            trans[arr[i + 1]] += 1.0
    tsum = sum(trans)
    trans_p = [c / tsum for c in trans]

    ent20 = -sum(max(p, 1e-9) * math.log2(max(p, 1e-9)) for p in f20) / math.log2(3.0)
    shift_pb = (f10[0] - full_f[0]) - (f10[1] - full_f[1])

    return [
        full_f[0], full_f[1], full_f[2],
        f5[0], f5[1], f5[2],
        f10[0], f10[1], f10[2],
        f20[0], f20[1], f20[2],
        f50[0], f50[1],
        last_oh[0], last_oh[1], last_oh[2],
        streak_norm,
        alt_rate(10),
        alt_rate(20),
        trans_p[0], trans_p[1],
        ent20,
        shift_pb,
    ]


def build_supervised_dataset(history: Sequence[str], min_prefix: int = 5) -> Tuple[List[List[float]], List[int]]:
    n = len(history)
    if n <= min_prefix:
        return [], []
    X: List[List[float]] = []
    y: List[int] = []
    for t in range(min_prefix, n):
        X.append(build_causal_features(history[:t]))
        y.append(OUTCOME_TO_IDX[history[t]])
    return X, y


class StdlibStorage:
    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or str(Path(__file__).resolve().parent / "bacbo_dados.db")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rounds (
                    position INTEGER PRIMARY KEY,
                    outcome TEXT NOT NULL CHECK (outcome IN ('P', 'B', 'T')),
                    player_dice INTEGER,
                    banker_dice INTEGER,
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL,
                    updated_at TEXT,
                    is_corrected INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY,
                    position INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    suggested_outcome TEXT NOT NULL,
                    prob_p REAL NOT NULL,
                    prob_b REAL NOT NULL,
                    prob_t REAL NOT NULL,
                    confidence REAL NOT NULL,
                    confidence_label TEXT NOT NULL,
                    sufficient_evidence INTEGER NOT NULL,
                    strategies_snapshot_json TEXT NOT NULL,
                    actual_outcome TEXT,
                    evaluation_status TEXT NOT NULL DEFAULT 'PENDING',
                    is_correct INTEGER,
                    evaluated_at TEXT,
                    superseded_by_revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_pred_pos ON predictions(position, strategy_id, superseded_by_revision);
                CREATE TABLE IF NOT EXISTS audit_revisions (
                    revision_id TEXT PRIMARY KEY,
                    position INTEGER NOT NULL,
                    old_outcome TEXT NOT NULL,
                    new_outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    affected_prediction_ids_json TEXT NOT NULL,
                    prior_records_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS adaptive_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    weights_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def get_rounds(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM rounds ORDER BY position ASC").fetchall()]

    def get_outcomes(self) -> List[str]:
        with self._lock, self._connect() as conn:
            return [str(r["outcome"]) for r in conn.execute("SELECT outcome FROM rounds ORDER BY position ASC").fetchall()]

    def append_round(self, outcome: str, player_dice: Optional[int] = None, banker_dice: Optional[int] = None, source: str = "manual") -> Dict[str, Any]:
        norm = normalize_outcome(outcome)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            max_pos = conn.execute("SELECT COALESCE(MAX(position), 0) AS m FROM rounds").fetchone()["m"]
            next_pos = int(max_pos) + 1
            conn.execute(
                "INSERT INTO rounds (position, outcome, player_dice, banker_dice, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (next_pos, norm, player_dice, banker_dice, source, now),
            )
            return {
                "position": next_pos, "outcome": norm, "player_dice": player_dice,
                "banker_dice": banker_dice, "source": source, "created_at": now, "is_corrected": 0,
            }

    def save_prediction(
        self, position: int, model_version: str, strategy_id: str, strategy_name: str,
        suggested_outcome: str, probabilities: Dict[str, float], confidence: float,
        conf_label: str, sufficient_evidence: bool, snapshot: Dict[str, Any],
    ) -> str:
        with self._lock, self._connect() as conn:
            ex = conn.execute(
                "SELECT id FROM predictions WHERE position=? AND strategy_id=? AND superseded_by_revision=0",
                (position, strategy_id),
            ).fetchone()
            if ex:
                return str(ex["id"])
            pid = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO predictions (
                    id, position, created_at, model_version, strategy_id, strategy_name,
                    suggested_outcome, prob_p, prob_b, prob_t, confidence, confidence_label,
                    sufficient_evidence, strategies_snapshot_json, evaluation_status, superseded_by_revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0)
                """,
                (
                    pid, position, utc_now_iso(), model_version, strategy_id, strategy_name,
                    suggested_outcome, probabilities["P"], probabilities["B"], probabilities["T"],
                    confidence, conf_label, 1 if sufficient_evidence else 0, json.dumps(snapshot),
                ),
            )
            return pid

    def evaluate_pending(self, position: int, actual_outcome: str) -> int:
        norm = normalize_outcome(actual_outcome)
        now = utc_now_iso()
        count = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, suggested_outcome FROM predictions WHERE position=? AND evaluation_status='PENDING' AND superseded_by_revision=0",
                (position,),
            ).fetchall()
            for r in rows:
                sugg = str(r["suggested_outcome"])
                if sugg == NO_SUGGESTION:
                    status, corr = "ABSTAINED", None
                elif sugg == norm:
                    status, corr = "HIT", 1
                else:
                    status, corr = "MISS", 0
                conn.execute(
                    "UPDATE predictions SET actual_outcome=?, evaluation_status=?, is_correct=?, evaluated_at=? WHERE id=?",
                    (norm, status, corr, now, r["id"]),
                )
                count += 1
        return count

    def correct_round(self, position: int, new_outcome: str, reason: str) -> Dict[str, Any]:
        norm_new = normalize_outcome(new_outcome)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM rounds WHERE position=?", (position,)).fetchone()
            if not row:
                raise ValueError(f"Posição {position} não encontrada.")
            old_out = str(row["outcome"])
            if old_out == norm_new:
                raise ValueError("Novo resultado igual ao atual.")
            affected = conn.execute(
                "SELECT * FROM predictions WHERE position >= ? AND superseded_by_revision=0 ORDER BY position ASC",
                (position,),
            ).fetchall()
            prior_records = [dict(a) for a in affected]
            affected_ids = [str(a["id"]) for a in affected]
            if affected_ids:
                ph = ",".join("?" for _ in affected_ids)
                conn.execute(f"UPDATE predictions SET superseded_by_revision=1 WHERE id IN ({ph})", affected_ids)
            conn.execute(
                "UPDATE rounds SET outcome=?, updated_at=?, is_corrected=1 WHERE position=?",
                (norm_new, now, position),
            )
            rev_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO audit_revisions (revision_id, position, old_outcome, new_outcome, reason, affected_prediction_ids_json, prior_records_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rev_id, position, old_out, norm_new, reason or "Correção manual", json.dumps(affected_ids), json.dumps(prior_records), now),
            )
            return {"revision_id": rev_id, "position": position, "old_outcome": old_out, "new_outcome": norm_new, "prior_records_count": len(prior_records)}

    def get_predictions(self, strategy_id: Optional[str] = None, include_superseded: bool = False, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        q = "SELECT * FROM predictions WHERE 1=1"
        p: List[Any] = []
        if not include_superseded:
            q += " AND superseded_by_revision=0"
        if strategy_id:
            q += " AND strategy_id=?"
            p.append(strategy_id)
        q += " ORDER BY position DESC, created_at DESC"
        if limit is not None:
            q += " LIMIT ?"
            p.append(limit)
        with self._lock, self._connect() as conn:
            return [dict(r) for r in conn.execute(q, p).fetchall()]

    def get_revisions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_revisions ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["affected_prediction_ids"] = json.loads(d.pop("affected_prediction_ids_json"))
                d["prior_records_count"] = len(json.loads(d.pop("prior_records_json")))
                out.append(d)
            return out

    def get_adaptive_weights(self) -> Optional[Dict[str, float]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT weights_json FROM adaptive_state WHERE id=1").fetchone()
            return json.loads(r["weights_json"]) if r else None

    def save_adaptive_weights(self, weights: Dict[str, float]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO adaptive_state (id, weights_json, updated_at) VALUES (1, ?, ?) ON CONFLICT(id) DO UPDATE SET weights_json=excluded.weights_json, updated_at=excluded.updated_at",
                (json.dumps(weights), utc_now_iso()),
            )

    def clear_all(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript("DELETE FROM predictions; DELETE FROM rounds; DELETE FROM audit_revisions; DELETE FROM adaptive_state;")


# ==============================================================================
# ESTRATÉGIAS 1 A 6 (ESTATÍSTICAS, SEQUÊNCIAS, MARKOV, PADRÕES, TESTES)
# ==============================================================================

def _freq_stats(seq: Sequence[str]) -> Dict[str, Any]:
    n = len(seq)
    cnt = {k: 0 for k in OUTCOMES}
    for x in seq:
        if x in cnt:
            cnt[x] += 1
    rel = {k: (cnt[k] / n if n > 0 else THEORETICAL_PROBS[k]) for k in OUTCOMES}
    pct = {k: round(rel[k] * 100.0, 2) for k in OUTCOMES}
    return {"n": n, "counts": cnt, "relative": rel, "percent": pct}


def analyze_historical_frequency(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    full = _freq_stats(history)
    rec = _freq_stats(history[-20:])
    if n < 10:
        return StrategyResult("historical_frequency", "Frequência Histórica", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Amostra insuficiente ({n}; mínimo 10).", {"full_history": full})
    probs = shrink_to_theoretical(full["relative"], n, 40.0)
    tv = 0.5 * sum(abs(full["relative"][k] - rec["relative"][k]) for k in OUTCOMES)
    best = max(OUTCOMES, key=lambda k: probs[k])
    sp = sorted(probs.values(), reverse=True)
    conf = min(0.85, max(0.25, 0.30 * min(1.0, math.log1p(n) / math.log1p(200)) + min(0.45, (sp[0] - sp[1]) * 3.5)))
    suff = n >= 15
    return StrategyResult(
        "historical_frequency", "Frequência Histórica", best if suff else NO_SUGGESTION, probs, n, round(conf, 4),
        confidence_label(conf, suff), suff,
        f"Acumulado em {n} rondas: P={full['percent']['P']}%, B={full['percent']['B']}%, T={full['percent']['T']}%. Divergência recente: {tv*100:.1f} pp.",
        {"full_history": full, "recent_20": rec, "tv_distance": round(tv, 4)},
    )


def analyze_moving_frequency(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    full = _freq_stats(history)
    base_w = {5: 0.08, 10: 0.16, 20: 0.28, 30: 0.22, 50: 0.16, 100: 0.10}
    blended = {k: 0.0 for k in OUTCOMES}
    tot_w = 0.0
    windows: Dict[str, Any] = {}
    for w in (5, 10, 20, 30, 50, 100):
        sl = history[-w:] if n > 0 else []
        ws = _freq_stats(sl)
        zs: Dict[str, float] = {}
        for k in OUTCOMES:
            p0 = min(max(full["relative"][k], 0.02), 0.98)
            se = math.sqrt(p0 * (1.0 - p0) / max(len(sl), 1))
            zs[k] = round((ws["relative"][k] - p0) / se, 2) if sl else 0.0
        windows[f"last_{w}"] = {"window": w, "actual_samples": len(sl), "percent": ws["percent"], "z_scores": zs}
        if len(sl) >= min(w, 5):
            sh = shrink_to_theoretical(ws["relative"], len(sl), 22.0)
            we = base_w[w] * (0.5 + 0.5 * len(sl) / w)
            for k in OUTCOMES:
                blended[k] += we * sh[k]
            tot_w += we
    if n < 10 or tot_w <= 0:
        return StrategyResult("moving_frequency", "Frequência Móvel", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Dados insuficientes ({n}; mínimo 10).", {"windows": windows})
    probs = normalize_probs({k: blended[k] / tot_w for k in OUTCOMES})
    z20 = windows["last_20"]["z_scores"]
    max_z = max(abs(z20[k]) for k in OUTCOMES)
    shift = n >= 30 and max_z >= 1.96
    best = max(OUTCOMES, key=lambda k: probs[k])
    sp = sorted(probs.values(), reverse=True)
    conf = min(0.82, max(0.24, 0.30 + min(0.35, (sp[0] - sp[1]) * 3.0) + (0.10 if shift else 0.0)))
    suff = n >= 15
    return StrategyResult(
        "moving_frequency", "Frequência Móvel", best if suff else NO_SUGGESTION, probs, n, round(conf, 4),
        confidence_label(conf, suff), suff,
        f"Janelas 5/10/20/30/50/100 combinadas. {'Alteração recente detetada nos últimos 20.' if shift else 'Sem desvio extremo nas janelas móveis.'}",
        {"windows": windows, "shift_detected": shift},
    )


def analyze_sequences(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    if n < 12:
        return StrategyResult("sequence_analysis", "Análise de Sequências", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Mínimo 12 rondas (atual: {n}).", {})
    cur = history[-1]
    cur_len = 1
    for i in range(n - 2, -1, -1):
        if history[i] == cur:
            cur_len += 1
        else:
            break
    reps = sum(1 for i in range(n - 1) if history[i] == history[i + 1])
    alt_rate = ((n - 1) - reps) / max(n - 1, 1)

    target_len = min(cur_len, 3)
    matched: List[str] = []
    exact_m: List[str] = []
    rl, prev = 0, None
    for i in range(n - 1):
        v = history[i]
        rl = rl + 1 if v == prev else 1
        prev = v
        if v == cur:
            if rl >= target_len:
                matched.append(history[i + 1])
            if rl == cur_len:
                exact_m.append(history[i + 1])
    used = exact_m if len(exact_m) >= 8 else matched
    sup = len(used)
    if sup >= 5:
        c = Counter(used)
        probs = shrink_to_theoretical({k: c.get(k, 0) / sup for k in OUTCOMES}, sup, 18.0)
    else:
        probs = dict(THEORETICAL_PROBS)
    best = max(OUTCOMES, key=lambda k: probs[k])
    sp = sorted(probs.values(), reverse=True)
    suff = n >= 18 and sup >= 5
    conf = min(0.78, max(0.22, 0.25 + 0.25 * min(1.0, sup / 30.0) + min(0.30, (sp[0] - sp[1]) * 3.0)))
    return StrategyResult(
        "sequence_analysis", "Análise de Sequências", best if suff else NO_SUGGESTION, probs, n, round(conf, 4),
        confidence_label(conf, suff), suff,
        f"Sequência atual: {cur_len}x {cur} ({sup} contextos semelhantes). Alternância global: {alt_rate*100:.1f}%.",
        {"current_streak": {"outcome": cur, "length": cur_len}, "similar_context_support": sup, "alternation_rate_pct": round(alt_rate * 100.0, 2)},
    )


def _markov_order(history: Sequence[str], order: int, alpha: float) -> Dict[str, Any]:
    n = len(history)
    if n <= order:
        return {"order": order, "context": None, "observations": 0, "probabilities": dict(THEORETICAL_PROBS)}
    trans: Dict[Tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for i in range(n - order):
        trans[tuple(history[i:i + order])][history[i + order]] += 1
    ctx = tuple(history[-order:])
    cnts = trans.get(ctx, Counter())
    obs = sum(cnts.values())
    pt = alpha * 3.0
    probs = normalize_probs({k: (cnts.get(k, 0) + pt * THEORETICAL_PROBS[k]) / (obs + pt) for k in OUTCOMES})
    return {"order": order, "context": "-".join(ctx), "observations": obs, "probabilities": probs}


def analyze_markov_models(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    if n < 15:
        return StrategyResult("markov_chain", "Cadeias de Markov", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Mínimo 15 rondas (atual: {n}).", {})
    m1 = _markov_order(history, 1, 2.5)
    m2 = _markov_order(history, 2, 3.5)
    m3 = _markov_order(history, 3, 4.5) if n >= 30 else {"order": 3, "context": "-".join(history[-3:]), "observations": 0, "probabilities": dict(THEORETICAL_PROBS)}
    w1 = min(1.0, m1["observations"] / 20.0) * 0.45
    w2 = min(1.0, m2["observations"] / 15.0) * 0.35 if m2["observations"] >= 4 else 0.0
    w3 = min(1.0, m3["observations"] / 12.0) * 0.25 if m3["observations"] >= 5 else 0.0
    ws = w1 + w2 + w3
    blended = dict(THEORETICAL_PROBS) if ws <= 0 else normalize_probs({
        k: (w1 * m1["probabilities"][k] + w2 * m2["probabilities"][k] + w3 * m3["probabilities"][k]) / ws
        for k in OUTCOMES
    })
    best = max(OUTCOMES, key=lambda k: blended[k])
    sp = sorted(blended.values(), reverse=True)
    suff = n >= 18 and m1["observations"] >= 5
    conf = min(0.82, max(0.22, 0.25 + 0.25 * min(1.0, m1["observations"] / 40.0) + 0.15 * min(1.0, m2["observations"] / 20.0) + min(0.25, (sp[0] - sp[1]) * 3.0)))
    return StrategyResult(
        "markov_chain", "Cadeias de Markov", best if suff else NO_SUGGESTION, blended, n, round(conf, 4),
        confidence_label(conf, suff), suff,
        f"Ord.1 ({m1['context']}): {m1['observations']} obs | Ord.2 ({m2['context']}): {m2['observations']} obs | Ord.3: {m3['observations']} obs.",
        {"orders": {"order_1": m1, "order_2": m2, "order_3": m3}},
    )


def analyze_patterns(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    if n < 20:
        return StrategyResult("pattern_transition", "Padrões e Transições", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Mínimo 20 rondas (atual: {n}).", {})
    matched_probs = dict(THEORETICAL_PROBS)
    sup, p_val, ctx_str = 0, 1.0, ""
    for kl in (3, 2):
        cur = tuple(history[-kl:])
        nxts = [history[i + kl] for i in range(n - kl) if tuple(history[i:i + kl]) == cur]
        if len(nxts) >= 5:
            cnt = Counter(nxts)
            sup = len(nxts)
            matched_probs = shrink_to_theoretical({k: cnt.get(k, 0) / sup for k in OUTCOMES}, sup, 24.0)
            ctx_str = "-".join(cur)
            dom = max(OUTCOMES, key=lambda o: cnt.get(o, 0))
            p_val = binom_sf_greater(cnt.get(dom, 0), sup, THEORETICAL_PROBS[dom])
            break
    best = max(OUTCOMES, key=lambda k: matched_probs[k])
    sp = sorted(matched_probs.values(), reverse=True)
    margin = sp[0] - sp[1]
    has_ev = sup >= 6 and (p_val < 0.25 or margin >= 0.06)
    conf = min(0.78, max(0.20, 0.22 + (0.20 if p_val < 0.05 else 0.06) + 0.20 * min(1.0, sup / 25.0)))
    return StrategyResult(
        "pattern_transition", "Padrões e Transições", best if has_ev else NO_SUGGESTION, matched_probs, n, round(conf, 4),
        confidence_label(conf, has_ev), has_ev,
        f"Contexto ({ctx_str or 'N/D'}): {sup} ocorrências (p={p_val:.3f}).",
        {"matched_context": ctx_str, "matched_support": sup, "matched_p_value": round(p_val, 4)},
    )


def analyze_statistical_tests(history: Sequence[str]) -> StrategyResult:
    n = len(history)
    if n < 20:
        return StrategyResult("statistical_tests", "Análise Estatística", NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Mínimo 20 rondas (atual: {n}).", {})
    cnt = {k: sum(1 for x in history if x == k) for k in OUTCOMES}
    # 1. Qui-quadrado aderência
    chi2_gof = sum(((cnt[k] - THEORETICAL_PROBS[k] * n) ** 2) / (THEORETICAL_PROBS[k] * n) for k in OUTCOMES)
    p_gof = chi2_sf(chi2_gof, 2)

    # 2. Qui-quadrado independência 1ª ordem
    tbl = [[0.0] * 3 for _ in range(3)]
    for i in range(n - 1):
        tbl[OUTCOME_TO_IDX[history[i]]][OUTCOME_TO_IDX[history[i + 1]]] += 1.0
    row_s = [sum(r) for r in tbl]
    col_s = [sum(tbl[r][c] for r in range(3)) for c in range(3)]
    tot_t = sum(row_s)
    chi2_ind = 0.0
    active_r = sum(1 for s in row_s if s > 0)
    active_c = sum(1 for s in col_s if s > 0)
    for r in range(3):
        for c in range(3):
            exp = (row_s[r] * col_s[c]) / tot_t if tot_t > 0 else 0.0
            if exp > 0:
                chi2_ind += ((tbl[r][c] - exp) ** 2) / exp
    df_ind = max(1, (active_r - 1) * (active_c - 1))
    p_ind = chi2_sf(chi2_ind, df_ind) if (active_r >= 2 and active_c >= 2) else 1.0

    # 3. Autocorrelação lag-1 em P
    ps = [1.0 if x == "P" else 0.0 for x in history]
    m1, m2 = sum(ps[:-1]) / (n - 1), sum(ps[1:]) / (n - 1)
    num = sum((ps[i] - m1) * (ps[i + 1] - m2) for i in range(n - 1))
    den = math.sqrt(sum((ps[i] - m1) ** 2 for i in range(n - 1)) * sum((ps[i + 1] - m2) ** 2 for i in range(n - 1)))
    acf1 = num / den if den > 1e-9 else 0.0
    p_acf = 2.0 * (1.0 - norm_cdf(abs(acf1 * math.sqrt(max(n - 1, 1)))))

    # 4. Runs test (P vs B)
    pb = [x for x in history if x in ("P", "B")]
    n1 = sum(1 for x in pb if x == "P")
    n2 = len(pb) - n1
    p_runs = 1.0
    if len(pb) >= 15 and n1 >= 3 and n2 >= 3:
        runs = 1 + sum(1 for i in range(1, len(pb)) if pb[i] != pb[i - 1])
        exp_r = 1.0 + (2.0 * n1 * n2) / len(pb)
        var_r = (2.0 * n1 * n2 * (2.0 * n1 * n2 - len(pb))) / ((len(pb) ** 2) * (len(pb) - 1.0))
        if var_r > 0:
            p_runs = 2.0 * (1.0 - norm_cdf(abs((runs - exp_r) / math.sqrt(var_r))))

    # Correção Holm-Bonferroni
    raw_ps = {"chi2_goodness_of_fit": p_gof, "chi2_independence": p_ind, "autocorrelation_lag1": p_acf, "runs_test_pb": p_runs}
    items = sorted(raw_ps.items(), key=lambda kv: kv[1])
    holm: Dict[str, Dict[str, Any]] = {}
    rmax = 0.0
    for idx, (k, pv) in enumerate(items):
        adj = min(1.0, pv * (len(items) - idx))
        rmax = max(rmax, adj)
        holm[k] = {"raw_p": round(pv, 5), "holm_adjusted_p": round(rmax, 5), "significant_0_05": rmax < 0.05}
    any_sig = any(v["significant_0_05"] for v in holm.values())

    emp = {k: cnt[k] / n for k in OUTCOMES}
    probs = shrink_to_theoretical(emp, n, 25.0 if any_sig else 80.0)
    best = max(OUTCOMES, key=lambda k: probs[k])
    conf = 0.68 if any_sig else 0.30
    return StrategyResult(
        "statistical_tests", "Análise Estatística", best if any_sig else NO_SUGGESTION, probs, n, conf,
        confidence_label(conf, any_sig), any_sig,
        "Desvio significativo após Holm-Bonferroni." if any_sig else "Sem evidência contra independência (p_adj >= 0.05 após Holm-Bonferroni).",
        {"holm_bonferroni": holm, "acf1": round(acf1, 4)},
    )


# ==============================================================================
# ESTRATÉGIA 7: MODELOS DE MACHINE LEARNING EM PYTHON PURO (SEM SKLEARN/NUMPY)
# ==============================================================================

def _standardize_fit_transform(X: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / max(n, 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    Xs = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    return Xs, means, stds


def _standardize_row(row: List[float], means: List[float], stds: List[float]) -> List[float]:
    return [(row[j] - means[j]) / stds[j] for j in range(len(row))]


class PureLogisticRegression:
    def __init__(self, lr: float = 0.08, reg: float = 0.05, epochs: int = 90) -> None:
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.W: List[List[float]] = []
        self.b: List[float] = [0.0, 0.0, 0.0]
        self.means: List[float] = []
        self.stds: List[float] = []

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        Xs, self.means, self.stds = _standardize_fit_transform(X)
        n = len(Xs)
        d = len(Xs[0])
        self.W = [[0.0] * d for _ in range(3)]
        self.b = [0.0, 0.0, 0.0]
        for _ in range(self.epochs):
            grad_w = [[0.0] * d for _ in range(3)]
            grad_b = [0.0, 0.0, 0.0]
            for i in range(n):
                logits = [sum(self.W[c][j] * Xs[i][j] for j in range(d)) + self.b[c] for c in range(3)]
                ml = max(logits)
                exps = [math.exp(l - ml) for l in logits]
                s = sum(exps)
                probs = [e / s for e in exps]
                for c in range(3):
                    err = probs[c] - (1.0 if y[i] == c else 0.0)
                    grad_b[c] += err
                    for j in range(d):
                        grad_w[c][j] += err * Xs[i][j]
            for c in range(3):
                self.b[c] -= self.lr * (grad_b[c] / n)
                for j in range(d):
                    self.W[c][j] -= self.lr * (grad_w[c][j] / n + self.reg * self.W[c][j])

    def predict_proba(self, row: List[float]) -> Dict[str, float]:
        xs = _standardize_row(row, self.means, self.stds)
        logits = [sum(self.W[c][j] * xs[j] for j in range(len(xs))) + self.b[c] for c in range(3)]
        ml = max(logits)
        exps = [math.exp(l - ml) for l in logits]
        s = sum(exps)
        return temperature_calibrate(normalize_probs({IDX_TO_OUTCOME[c]: exps[c] / s for c in range(3)}), 1.2)


class _TreeNode:
    def __init__(self, probs: List[float], feat: Optional[int] = None, thresh: float = 0.0, left: Optional[_TreeNode] = None, right: Optional[_TreeNode] = None) -> None:
        self.probs = probs
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right


def _gini(counts: List[int], total: int) -> float:
    if total <= 0:
        return 0.0
    return 1.0 - sum((c / total) ** 2 for c in counts)


def _build_tree(X: List[List[float]], y: List[int], indices: List[int], depth: int, max_depth: int, min_leaf: int, rng: random.Random, max_feats: int) -> _TreeNode:
    cnts = [0, 0, 0]
    for i in indices:
        cnts[y[i]] += 1
    tot = len(indices)
    probs = [(cnts[c] + 0.5) / (tot + 1.5) for c in range(3)]
    if depth >= max_depth or tot < 2 * min_leaf or max(cnts) == tot:
        return _TreeNode(probs)

    d = len(X[0])
    feat_candidates = rng.sample(range(d), min(max_feats, d))
    best_gain = 0.0
    parent_gini = _gini(cnts, tot)
    best_split: Optional[Tuple[int, float, List[int], List[int]]] = None

    for f in feat_candidates:
        vals = sorted({X[i][f] for i in indices})
        if len(vals) < 2:
            continue
        # Testar até 6 limiares quantis para velocidade
        step = max(1, len(vals) // 6)
        thresholds = [(vals[k] + vals[min(k + 1, len(vals) - 1)]) / 2.0 for k in range(0, len(vals) - 1, step)]
        for th in thresholds:
            left_idx, right_idx = [], []
            l_cnt, r_cnt = [0, 0, 0], [0, 0, 0]
            for i in indices:
                if X[i][f] <= th:
                    left_idx.append(i)
                    l_cnt[y[i]] += 1
                else:
                    right_idx.append(i)
                    r_cnt[y[i]] += 1
            if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
                continue
            g = (len(left_idx) / tot) * _gini(l_cnt, len(left_idx)) + (len(right_idx) / tot) * _gini(r_cnt, len(right_idx))
            gain = parent_gini - g
            if gain > best_gain:
                best_gain = gain
                best_split = (f, th, left_idx, right_idx)

    if best_split is None:
        return _TreeNode(probs)
    f, th, li, ri = best_split
    return _TreeNode(
        probs, feat=f, thresh=th,
        left=_build_tree(X, y, li, depth + 1, max_depth, min_leaf, rng, max_feats),
        right=_build_tree(X, y, ri, depth + 1, max_depth, min_leaf, rng, max_feats),
    )


def _eval_tree(node: _TreeNode, row: List[float]) -> List[float]:
    cur = node
    while cur.feat is not None and cur.left is not None and cur.right is not None:
        cur = cur.left if row[cur.feat] <= cur.thresh else cur.right
    return cur.probs


class PureRandomForest:
    def __init__(self, n_trees: int = 25, max_depth: int = 3, min_leaf: int = 4) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.trees: List[_TreeNode] = []

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        rng = random.Random(42)
        n = len(X)
        max_feats = max(3, int(math.sqrt(len(X[0]))))
        self.trees = []
        for _ in range(self.n_trees):
            sample = [rng.randrange(n) for _ in range(n)]
            self.trees.append(_build_tree(X, y, sample, 0, self.max_depth, self.min_leaf, rng, max_feats))

    def predict_proba(self, row: List[float]) -> Dict[str, float]:
        avg = [0.0, 0.0, 0.0]
        for t in self.trees:
            p = _eval_tree(t, row)
            for c in range(3):
                avg[c] += p[c] / len(self.trees)
        return temperature_calibrate(normalize_probs({IDX_TO_OUTCOME[c]: avg[c] for c in range(3)}), 1.2)


class PureGradientBoosting:
    """Gradient Boosting multiclasse por árvores rasas (depth=2) sobre resíduos logísticos."""
    def __init__(self, n_rounds: int = 12, lr: float = 0.12) -> None:
        self.n_rounds = n_rounds
        self.lr = lr
        self.stumps: List[List[Tuple[int, float, float, float]]] = []
        self.base_logits: List[float] = [0.0, 0.0, 0.0]

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        n = len(X)
        d = len(X[0])
        cnt = [sum(1 for v in y if v == c) for c in range(3)]
        self.base_logits = [math.log(max(cnt[c], 1) / n) for c in range(3)]
        F = [list(self.base_logits) for _ in range(n)]
        self.stumps = []
        for _ in range(self.n_rounds):
            round_stumps: List[Tuple[int, float, float, float]] = []
            # Calcular probabilidades softmax correntes
            probs = []
            for i in range(n):
                m = max(F[i])
                ex = [math.exp(v - m) for v in F[i]]
                s = sum(ex)
                probs.append([e / s for e in ex])
            for c in range(3):
                res = [(1.0 if y[i] == c else 0.0) - probs[i][c] for i in range(n)]
                best_err = float("inf")
                best_stump = (0, 0.0, 0.0, 0.0)
                for f in range(0, d, 2):
                    vals = sorted({X[i][f] for i in range(n)})
                    if len(vals) < 2:
                        continue
                    th = vals[len(vals) // 2]
                    l_res = [res[i] for i in range(n) if X[i][f] <= th]
                    r_res = [res[i] for i in range(n) if X[i][f] > th]
                    if not l_res or not r_res:
                        continue
                    lm = sum(l_res) / len(l_res)
                    rm = sum(r_res) / len(r_res)
                    sse = sum((v - lm) ** 2 for v in l_res) + sum((v - rm) ** 2 for v in r_res)
                    if sse < best_err:
                        best_err = sse
                        best_stump = (f, th, lm, rm)
                f, th, lm, rm = best_stump
                for i in range(n):
                    F[i][c] += self.lr * (lm if X[i][f] <= th else rm)
                round_stumps.append(best_stump)
            self.stumps.append(round_stumps)

    def predict_proba(self, row: List[float]) -> Dict[str, float]:
        logits = list(self.base_logits)
        for round_stumps in self.stumps:
            for c, (f, th, lm, rm) in enumerate(round_stumps):
                logits[c] += self.lr * (lm if row[f] <= th else rm)
        m = max(logits)
        ex = [math.exp(v - m) for v in logits]
        s = sum(ex)
        return temperature_calibrate(normalize_probs({IDX_TO_OUTCOME[c]: ex[c] / s for c in range(3)}), 1.2)


class PureGaussianNB:
    def __init__(self, var_smoothing: float = 1e-2) -> None:
        self.var_smoothing = var_smoothing
        self.priors: List[float] = [1 / 3, 1 / 3, 1 / 3]
        self.means: List[List[float]] = []
        self.vars: List[List[float]] = []

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        n = len(X)
        d = len(X[0])
        self.priors = [max(sum(1 for v in y if v == c), 1) / n for c in range(3)]
        self.means, self.vars = [], []
        for c in range(3):
            Xc = [X[i] for i in range(n) if y[i] == c]
            if not Xc:
                Xc = X
            m = [sum(row[j] for row in Xc) / len(Xc) for j in range(d)]
            v = [sum((row[j] - m[j]) ** 2 for row in Xc) / len(Xc) + self.var_smoothing for j in range(d)]
            self.means.append(m)
            self.vars.append(v)

    def predict_proba(self, row: List[float]) -> Dict[str, float]:
        log_ps = []
        for c in range(3):
            lp = math.log(self.priors[c])
            for j, val in enumerate(row):
                var = self.vars[c][j]
                lp += -0.5 * math.log(2.0 * math.pi * var) - ((val - self.means[c][j]) ** 2) / (2.0 * var)
            log_ps.append(lp)
        ml = max(log_ps)
        ex = [math.exp(v - ml) for v in log_ps]
        s = sum(ex)
        return temperature_calibrate(normalize_probs({IDX_TO_OUTCOME[c]: ex[c] / s for c in range(3)}), 1.25)


def _make_ml_model(mid: str) -> Any:
    if mid == "logistic_regression":
        return PureLogisticRegression()
    if mid == "random_forest":
        return PureRandomForest()
    if mid == "gradient_boosting":
        return PureGradientBoosting()
    return PureGaussianNB()


def run_ml_strategies(history: Sequence[str], skip_oos: bool = False) -> List[StrategyResult]:
    n = len(history)
    specs = [
        ("logistic_regression", "Regressão Logística"),
        ("random_forest", "Random Forest"),
        ("gradient_boosting", "Gradient Boosting"),
        ("stat_feature_classifier", "Classificador Estatístico"),
    ]
    if n < 30:
        return [
            StrategyResult(mid, mname, NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, f"Mínimo 30 rondas para ML + validação OOS (atual: {n}).", {"validated": False})
            for mid, mname in specs + [("ml_ensemble", "Ensemble ML")]
        ]

    X, y = build_supervised_dataset(history, 5)
    x_next = build_causal_features(history)
    if len(y) < 20 or len(set(y)) < 2:
        return [
            StrategyResult(mid, mname, NO_SUGGESTION, dict(THEORETICAL_PROBS), n, 0.15, "Insuficiente", False, "Variabilidade insuficiente.", {"validated": False})
            for mid, mname in specs + [("ml_ensemble", "Ensemble ML")]
        ]

    res_list: List[StrategyResult] = []
    weights: List[float] = []
    probs_all: List[Dict[str, float]] = []

    for mid, mname in specs:
        est = _make_ml_model(mid)
        est.fit(X, y)
        probs = est.predict_proba(x_next)

        oos_ll = None
        oos_hr = None
        oos_n = 0
        validated = skip_oos
        beats_ref = False

        if not skip_oos and len(y) > 22:
            start = max(18, len(y) - 16)
            step = 2
            p_eval, a_eval, hits = [], [], 0
            for t in range(start, len(y), step):
                if len(set(y[:t])) < 2:
                    continue
                m_oos = _make_ml_model(mid)
                m_oos.fit(X[:t], y[:t])
                pr = m_oos.predict_proba(X[t])
                pred = max(OUTCOMES, key=lambda k: pr[k])
                act = IDX_TO_OUTCOME[y[t]]
                p_eval.append(pr)
                a_eval.append(act)
                if pred == act:
                    hits += 1
            oos_n = len(a_eval)
            if oos_n >= 6:
                validated = True
                oos_ll = round(multiclass_log_loss(p_eval, a_eval), 4)
                oos_hr = round((hits / oos_n) * 100.0, 2)
                base_ll = multiclass_log_loss([dict(THEORETICAL_PROBS) for _ in a_eval], a_eval)
                beats_ref = oos_ll < base_ll

        best = max(OUTCOMES, key=lambda k: probs[k])
        sp = sorted(probs.values(), reverse=True)
        conf = min(0.76, max(0.22, (0.55 if beats_ref else 0.34) + min(0.18, (sp[0] - sp[1]) * 2.0)))
        just = (
            f"Treino causal ({len(y)} amostras). Validação OOS ({oos_n} passos): acerto {oos_hr}%, Log Loss {oos_ll}."
            if oos_ll is not None
            else f"Treino causal em {len(y)} amostras anteriores."
        )
        res_list.append(
            StrategyResult(
                mid, mname, best if validated else NO_SUGGESTION, probs, n, round(conf, 4),
                confidence_label(conf, validated), validated, just,
                {"validated": validated, "oos_samples": oos_n, "oos_hit_rate": oos_hr, "oos_log_loss": oos_ll, "beats_theoretical": beats_ref},
            )
        )
        probs_all.append(probs)
        weights.append(1.0 / max(oos_ll, 0.2) if oos_ll else 1.0)

    ws = sum(weights)
    ens_p = normalize_probs({k: sum((weights[i] / ws) * probs_all[i][k] for i in range(len(specs))) for k in OUTCOMES})
    ens_best = max(OUTCOMES, key=lambda k: ens_p[k])
    any_val = any(r.sufficient_evidence for r in res_list)
    avg_c = sum(r.statistical_confidence for r in res_list) / len(res_list)
    res_list.append(
        StrategyResult("ml_ensemble", "Ensemble ML", ens_best if any_val else NO_SUGGESTION, ens_p, n, round(avg_c, 4), confidence_label(avg_c, any_val), any_val, "Combinação OOS dos 4 modelos ML em Python puro.", {"validated": any_val})
    )
    return res_list


# ==============================================================================
# ESTRATÉGIA 8 (ADAPTATIVO), ENSEMBLE, PERFORMANCE E BACKTESTING WALK-FORWARD
# ==============================================================================

def _jsd(probs_list: Sequence[Dict[str, float]]) -> float:
    if len(probs_list) < 2:
        return 0.0
    m = {k: sum(p[k] for p in probs_list) / len(probs_list) for k in OUTCOMES}
    ent_m = -sum(m[k] * math.log(max(m[k], 1e-12)) for k in OUTCOMES)
    avg_e = sum(-sum(p[k] * math.log(max(p[k], 1e-12)) for k in OUTCOMES) for p in probs_list) / len(probs_list)
    return min(1.0, max(0.0, ent_m - avg_e) / math.log(len(OUTCOMES)))


def update_adaptive_weights(metrics: Dict[str, Dict[str, Any]], prev_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    prev = dict(prev_weights or DEFAULT_WEIGHTS)
    theo_ll = -sum(THEORETICAL_PROBS[k] * math.log(THEORETICAL_PROBS[k]) for k in OUTCOMES)
    new_w: Dict[str, float] = {}
    diag: Dict[str, Any] = {}
    for sid, bw in DEFAULT_WEIGHTS.items():
        m = metrics.get(sid, {})
        ev = int(m.get("evaluated_predictions", 0))
        hr = float(m.get("hit_rate", 0.0))
        rec_n = int(m.get("recent_20_evaluated", 0))
        rec_hr = float(m.get("recent_20_hit_rate", 0.0))
        ll = m.get("log_loss")
        pw = float(prev.get(sid, bw))
        deg = False
        if ev >= 15 and ll is not None:
            tw = bw * max(0.45, min(1.65, theo_ll / max(float(ll), 0.35)))
            if rec_n >= 10 and (hr - rec_hr) >= 10.0:
                deg = True
                tw *= 0.80
            alpha = 0.20 * min(1.0, ev / 40.0)
            uw = (1.0 - alpha) * pw + alpha * tw
            note = "Degradação recente detetada; peso reduzido." if deg else f"Adaptação ativa ({ev} aval., LL={ll})."
        else:
            uw = pw
            note = "Amostra insuficiente; peso base mantido."
        new_w[sid] = round(max(0.35, min(2.0, uw)), 4)
        diag[sid] = {"weight": new_w[sid], "previous_weight": round(pw, 4), "degradation_detected": deg, "note": note}
    mw = sum(new_w.values()) / len(new_w)
    new_w = {k: round(v / mw, 4) for k, v in new_w.items()}
    for sid in diag:
        diag[sid]["weight"] = new_w[sid]
    return {"weights": new_w, "diagnostics": diag}


def combine_ensemble(results: List[StrategyResult], metrics: Dict[str, Dict[str, Any]], adaptive: Dict[str, Any], total_rounds: int) -> Dict[str, Any]:
    weights = adaptive.get("weights", DEFAULT_WEIGHTS)
    active = [r for r in results if r.sufficient_evidence]
    insuff = [r.model_name for r in results if not r.sufficient_evidence]

    val_cands = [m for sid, m in metrics.items() if sid != "ensemble" and int(m.get("evaluated_predictions", 0)) >= 20]
    best_val = None
    if val_cands:
        val_cands.sort(key=lambda m: (float(m["log_loss"]) if m.get("log_loss") is not None else 99.0, -float(m.get("hit_rate", 0.0))))
        best_val = val_cands[0]

    if total_rounds < 15 or len(active) < 2:
        return {
            "engine_status": "Sem dados suficientes",
            "suggestion": NO_SUGGESTION,
            "probabilities": dict(THEORETICAL_PROBS),
            "statistical_confidence": 0.15,
            "confidence_label": "Insuficiente",
            "confidence_justification": f"{total_rounds} resultados registados (mínimo recomendado: 15).",
            "strategies_analyzed": len(results),
            "active_strategies_count": len(active),
            "agreeing_strategies": [],
            "disagreeing_strategies": [],
            "agreeing_count": 0,
            "disagreeing_count": 0,
            "divergence_score": 0.0,
            "high_divergence": False,
            "best_validated_model": best_val,
            "insufficient_models": insuff,
            "adaptive_diagnostics": adaptive.get("diagnostics", {}),
        }

    lin = {k: 0.0 for k in OUTCOMES}
    logp = {k: 0.0 for k in OUTCOMES}
    wt = 0.0
    for r in active:
        ew = float(weights.get(r.model_id, 1.0)) * (0.5 + 0.5 * r.statistical_confidence)
        for k in OUTCOMES:
            pk = max(r.probabilities[k], 1e-6)
            lin[k] += ew * pk
            logp[k] += ew * math.log(pk)
        wt += ew
    lin_n = normalize_probs({k: lin[k] / wt for k in OUTCOMES})
    log_n = normalize_probs({k: math.exp(logp[k] / wt) for k in OUTCOMES})
    raw = {k: 0.60 * lin_n[k] + 0.40 * log_n[k] for k in OUTCOMES}
    sa = min(0.85, total_rounds / (total_rounds + 25.0))
    comb = temperature_calibrate(normalize_probs({k: sa * raw[k] + (1.0 - sa) * THEORETICAL_PROBS[k] for k in OUTCOMES}), 1.08)

    jsd = _jsd([r.probabilities for r in active])
    top = max(OUTCOMES, key=lambda k: comb[k])
    sp = sorted(comb.values(), reverse=True)
    margin = sp[0] - sp[1]
    agr = [{"model_id": r.model_id, "model_name": r.model_name, "prediction": r.prediction, "confidence": r.statistical_confidence} for r in active if r.prediction == top]
    dis = [{"model_id": r.model_id, "model_name": r.model_name, "prediction": r.prediction, "confidence": r.statistical_confidence} for r in active if r.prediction != top]
    dis_ratio = len(dis) / len(active)
    high_div = jsd >= 0.045 or dis_ratio > 0.55

    conf = (
        0.35 * (sum(r.statistical_confidence for r in active) / len(active))
        + 0.30 * (len(agr) / len(active))
        + 0.20 * min(1.0, math.log1p(total_rounds) / math.log1p(150))
        + 0.15 * min(1.0, margin * 8.0)
    )
    if high_div:
        conf *= 0.72
    conf = max(0.18, min(0.86, conf))

    abstain = (margin < 0.015 and dis_ratio >= 0.5) or (high_div and margin < 0.03)
    sugg = NO_SUGGESTION if abstain else top
    just = (
        f"Divergência elevada ({len(agr)} concordam vs {len(dis)} discordam, JSD={jsd:.3f}). Sistema abstém-se."
        if abstain
        else f"Consenso calibrado de {len(agr)}/{len(active)} estratégias para {top} (margem {margin*100:.1f} pp)."
    )
    return {
        "engine_status": "Ativo",
        "suggestion": sugg,
        "probabilities": comb,
        "statistical_confidence": round(conf, 4),
        "confidence_label": confidence_label(conf, not abstain),
        "confidence_justification": just,
        "strategies_analyzed": len(results),
        "active_strategies_count": len(active),
        "agreeing_strategies": agr,
        "disagreeing_strategies": dis,
        "agreeing_count": len(agr),
        "disagreeing_count": len(dis),
        "divergence_score": round(jsd, 4),
        "high_divergence": high_div,
        "best_validated_model": best_val,
        "insufficient_models": insuff,
        "adaptive_diagnostics": adaptive.get("diagnostics", {}),
    }


def compute_metrics(storage: StdlibStorage, sid: str, sname: str) -> Dict[str, Any]:
    rows = sorted(storage.get_predictions(strategy_id=sid, include_superseded=False), key=lambda r: (int(r["position"]), str(r["created_at"])))
    ev = [r for r in rows if r["evaluation_status"] in ("HIT", "MISS")]
    pend = [r for r in rows if r["evaluation_status"] == "PENDING"]
    hits = sum(1 for r in ev if r["evaluation_status"] == "HIT")
    misses = len(ev) - hits
    hr = round((hits / len(ev)) * 100.0, 2) if ev else 0.0

    best_s, worst_s, ch, cm = 0, 0, 0, 0
    for r in ev:
        if r["evaluation_status"] == "HIT":
            ch += 1
            cm = 0
            best_s = max(best_s, ch)
        else:
            cm += 1
            ch = 0
            worst_s = max(worst_s, cm)

    rolling = {}
    for w in (10, 20, 50, 100):
        sub = ev[-w:]
        sh = sum(1 for r in sub if r["evaluation_status"] == "HIT")
        rolling[f"last_{w}"] = {"window": w, "evaluated": len(sub), "hits": sh, "misses": len(sub) - sh, "hit_rate": round((sh / len(sub)) * 100.0, 2) if sub else 0.0}

    probs_l = [{"P": float(r["prob_p"]), "B": float(r["prob_b"]), "T": float(r["prob_t"])} for r in ev]
    acts = [str(r["actual_outcome"]) for r in ev]
    ll = round(multiclass_log_loss(probs_l, acts), 4) if ev else None
    bs = round(multiclass_brier_score(probs_l, acts), 4) if ev else None
    ci_lo, ci_hi = wilson_ci(hits, len(ev))
    return {
        "strategy_id": sid, "strategy_name": sname, "total_predictions": len(rows),
        "evaluated_predictions": len(ev), "pending_predictions": len(pend),
        "hits": hits, "misses": misses, "hit_rate": hr, "miss_rate": round(100.0 - hr, 2) if ev else 0.0,
        "recent_20_hit_rate": rolling["last_20"]["hit_rate"], "recent_20_evaluated": rolling["last_20"]["evaluated"],
        "best_hit_streak": best_s, "worst_miss_streak": worst_s,
        "current_consecutive_hits": ch, "current_consecutive_misses": cm,
        "rolling": rolling, "log_loss": ll, "brier_score": bs,
        "ci_95_low_pct": round(ci_lo * 100.0, 2), "ci_95_high_pct": round(ci_hi * 100.0, 2),
        "sample_sufficient": len(ev) >= 20,
    }


def run_walk_forward_backtest(history: Sequence[str], warmup: int = 25, max_steps: int = 100) -> Dict[str, Any]:
    n = len(history)
    if n <= warmup + 5:
        return {"ok": False, "message": f"Mínimo {warmup + 6} rondas necessárias (atual: {n}).", "steps_evaluated": 0, "strategies": [], "baselines": {}}
    start = max(warmup, n - max_steps)
    recs: Dict[str, Dict[str, Any]] = {}
    aw = dict(DEFAULT_WEIGHTS)
    last_ml: List[StrategyResult] = []
    actuals_seq: List[str] = []

    for idx, t in enumerate(range(start, n)):
        pref = history[:t]
        act = history[t]
        actuals_seq.append(act)
        run_m = {}
        for sid, r in recs.items():
            ev_n = r["hits"] + r["misses"]
            run_m[sid] = {
                "strategy_id": sid, "strategy_name": r["name"], "evaluated_predictions": ev_n,
                "hit_rate": (r["hits"] / ev_n * 100.0) if ev_n else 0.0,
                "recent_20_evaluated": min(ev_n, 20), "recent_20_hit_rate": 0.0,
                "log_loss": multiclass_log_loss(r["probs"], r["actuals"]) if ev_n else None,
            }
        ad = update_adaptive_weights(run_m, aw)
        aw = ad["weights"]
        s_res = [
            analyze_historical_frequency(pref), analyze_moving_frequency(pref),
            analyze_sequences(pref), analyze_markov_models(pref),
            analyze_patterns(pref), analyze_statistical_tests(pref),
        ]
        if idx % 5 == 0 or not last_ml:
            last_ml = run_ml_strategies(pref, skip_oos=True)
        s_res.extend(last_ml)
        for sr in s_res:
            rec = recs.setdefault(sr.model_id, {"name": sr.model_name, "hits": 0, "misses": 0, "abstained": 0, "probs": [], "actuals": []})
            if sr.prediction == NO_SUGGESTION:
                rec["abstained"] += 1
            else:
                rec["probs"].append(sr.probabilities)
                rec["actuals"].append(act)
                rec["hits" if sr.prediction == act else "misses"] += 1
        ens = combine_ensemble(s_res, run_m, ad, len(pref))
        er = recs.setdefault("ensemble", {"name": "Ensemble Adaptativo", "hits": 0, "misses": 0, "abstained": 0, "probs": [], "actuals": []})
        if ens["suggestion"] == NO_SUGGESTION:
            er["abstained"] += 1
        else:
            er["probs"].append(ens["probabilities"])
            er["actuals"].append(act)
            er["hits" if ens["suggestion"] == act else "misses"] += 1

    theo_ll = round(multiclass_log_loss([dict(THEORETICAL_PROBS) for _ in actuals_seq], actuals_seq), 4)
    theo_bs = round(multiclass_brier_score([dict(THEORETICAL_PROBS) for _ in actuals_seq], actuals_seq), 4)
    summaries = []
    for sid, r in recs.items():
        ev = r["hits"] + r["misses"]
        ll = round(multiclass_log_loss(r["probs"], r["actuals"]), 4) if ev else None
        bs = round(multiclass_brier_score(r["probs"], r["actuals"]), 4) if ev else None
        hr = round((r["hits"] / ev) * 100.0, 2) if ev else 0.0
        pv = round(binom_sf_greater(r["hits"], ev, THEORETICAL_PROBS["P"]), 4) if ev else 1.0
        summaries.append({
            "strategy_id": sid, "strategy_name": r["name"], "evaluated": ev, "abstained": r["abstained"],
            "hits": r["hits"], "misses": r["misses"], "hit_rate": hr, "log_loss": ll, "brier_score": bs,
            "p_value_vs_theoretical": pv, "statistically_beats_reference": bool(ev and pv < 0.05 and ll is not None and ll < theo_ll),
        })
    summaries.sort(key=lambda x: (x["log_loss"] if x["log_loss"] is not None else 99.0, -x["hit_rate"]))
    return {
        "ok": True,
        "steps_evaluated": len(actuals_seq),
        "baselines": {"theoretical_bac_bo": {"expected_pb_pct": 44.37, "log_loss": theo_ll, "brier_score": theo_bs}},
        "strategies": summaries,
    }


# ==============================================================================
# SERVIÇO PRINCIPAL EM TEMPO REAL (12 PASSOS)
# ==============================================================================

class StandalonePredictionService:
    def __init__(self, db_path: Optional[str] = None) -> None:
        self.storage = StdlibStorage(db_path=db_path)
        self._lock = threading.RLock()
        self._last_results: List[StrategyResult] = []
        self._last_ensemble: Optional[Dict[str, Any]] = None
        self._refresh(save_pending=True)

    def _metrics_map(self) -> Dict[str, Dict[str, Any]]:
        return {sid: compute_metrics(self.storage, sid, sname) for sid, sname in STRATEGY_CATALOG}

    def _refresh(self, save_pending: bool = True, fast_ml: bool = False) -> Dict[str, Any]:
        hist = self.storage.get_outcomes()
        next_pos = len(hist) + 1
        mmap = self._metrics_map()
        ad = update_adaptive_weights(mmap, self.storage.get_adaptive_weights())
        self.storage.save_adaptive_weights(ad["weights"])

        res = [
            analyze_historical_frequency(hist), analyze_moving_frequency(hist),
            analyze_sequences(hist), analyze_markov_models(hist),
            analyze_patterns(hist), analyze_statistical_tests(hist),
        ] + run_ml_strategies(hist, skip_oos=fast_ml)

        ens = combine_ensemble(res, mmap, ad, len(hist))
        if save_pending and hist:
            snap = {r.model_id: {"prediction": r.prediction, "probs": r.probabilities} for r in res}
            for r in res:
                self.storage.save_prediction(next_pos, ENGINE_VERSION, r.model_id, r.model_name, r.prediction, r.probabilities, r.statistical_confidence, r.confidence_label, r.sufficient_evidence, snap[r.model_id])
            self.storage.save_prediction(next_pos, ENGINE_VERSION, "ensemble", "Ensemble Adaptativo", ens["suggestion"], ens["probabilities"], ens["statistical_confidence"], ens["confidence_label"], ens["suggestion"] != NO_SUGGESTION, snap)
        self._last_results = res
        self._last_ensemble = ens
        return ens

    def ingest_result(self, outcome: str, player_dice: Optional[int] = None, banker_dice: Optional[int] = None, source: str = "manual") -> Dict[str, Any]:
        with self._lock:
            rnd = self.storage.append_round(outcome, player_dice, banker_dice, source)
            self.storage.evaluate_pending(rnd["position"], rnd["outcome"])
            self._refresh(save_pending=True)
            return self.get_dashboard()

    def ingest_bulk(self, raw_seq: str | Sequence[str], source: str = "import") -> Dict[str, Any]:
        with self._lock:
            items = parse_bulk_outcomes(raw_seq) if isinstance(raw_seq, str) else [normalize_outcome(x) for x in raw_seq]
            for i, out in enumerate(items):
                rnd = self.storage.append_round(out, source=source)
                self.storage.evaluate_pending(rnd["position"], out)
                self._refresh(save_pending=True, fast_ml=(i < len(items) - 1 and i % 10 != 0))
            return self.get_dashboard()

    def import_sample(self) -> Dict[str, Any]:
        with self._lock:
            self.storage.clear_all()
            return self.ingest_bulk(SCREENSHOT_BAC_BO_SAMPLE, source="captura_bac_bo")

    def correct_round(self, position: int, new_outcome: str, reason: str) -> Dict[str, Any]:
        with self._lock:
            self.storage.correct_round(position, new_outcome, reason)
            rounds = self.storage.get_rounds()
            for r in [x for x in rounds if x["position"] >= position]:
                pos = r["position"]
                if pos > 1:
                    pref = [x["outcome"] for x in rounds if x["position"] < pos]
                    mmap = self._metrics_map()
                    ad = update_adaptive_weights(mmap, self.storage.get_adaptive_weights())
                    sr = [analyze_historical_frequency(pref), analyze_moving_frequency(pref), analyze_sequences(pref), analyze_markov_models(pref), analyze_patterns(pref), analyze_statistical_tests(pref)] + run_ml_strategies(pref, skip_oos=True)
                    ens = combine_ensemble(sr, mmap, ad, len(pref))
                    for item in sr:
                        self.storage.save_prediction(pos, f"{ENGINE_VERSION}-reeval", item.model_id, item.model_name, item.prediction, item.probabilities, item.statistical_confidence, item.confidence_label, item.sufficient_evidence, {})
                    self.storage.save_prediction(pos, f"{ENGINE_VERSION}-reeval", "ensemble", "Ensemble Adaptativo", ens["suggestion"], ens["probabilities"], ens["statistical_confidence"], ens["confidence_label"], ens["suggestion"] != NO_SUGGESTION, {})
                    self.storage.evaluate_pending(pos, r["outcome"])
            self._refresh(save_pending=True)
            return self.get_dashboard()

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self.storage.clear_all()
            self._refresh(save_pending=False)
            return self.get_dashboard()

    def get_dashboard(self, bar_limit: int = 100) -> Dict[str, Any]:
        with self._lock:
            rounds = self.storage.get_rounds()
            n = len(rounds)
            mmap = self._metrics_map()
            if self._last_ensemble is None:
                self._refresh(save_pending=False)
            preds = self.storage.get_predictions(strategy_id="ensemble", include_superseded=False)
            bar_rows = sorted([p for p in preds if p["evaluation_status"] in ("HIT", "MISS", "PENDING")], key=lambda r: int(r["position"]))[-bar_limit:]
            visual_bar = [
                {
                    "position": int(r["position"]), "suggested": r["suggested_outcome"],
                    "actual": r["actual_outcome"], "strategy": r["strategy_name"],
                    "status": r["evaluation_status"], "created_at": r["created_at"],
                    "prob": round(max(r["prob_p"], r["prob_b"], r["prob_t"]) * 100.0, 1),
                }
                for r in bar_rows
            ]
            return {
                "engine_version": ENGINE_VERSION,
                "next_position": n + 1,
                "total_rounds": n,
                "last_round": rounds[-1] if rounds else None,
                "rounds": rounds[-120:],
                "ensemble": self._last_ensemble,
                "performance": mmap["ensemble"],
                "visual_bar": visual_bar,
                "strategies": [mmap[sid] for sid, _ in STRATEGY_CATALOG],
                "diagnostics": [r.to_dict() for r in self._last_results],
                "revisions": self.storage.get_revisions(),
            }


# ==============================================================================
# INTERFACE WEB EMBUTIDA (SERVIDA DIRETAMENTE PELO PYTHON STDLIB)
# ==============================================================================

EMBEDDED_HTML = r"""<!doctype html>
<html lang="pt">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Bac Bo Quant Lab — Python Autónomo</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:20px; }
  .wrap { max-width:1160px; margin:0 auto; display:grid; gap:18px; }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; }
  h1,h2,h3 { margin:0 0 8px 0; }
  .row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }
  .btn { border:0; border-radius:8px; padding:10px 16px; font-weight:600; cursor:pointer; font-size:13px; }
  .btn-p { background:#1d4ed8; color:#fff; } .btn-b { background:#dc2626; color:#fff; } .btn-t { background:#d97706; color:#fff; }
  .btn-dark { background:#0f172a; color:#fff; } .btn-soft { background:#e2e8f0; color:#0f172a; }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-top:12px; }
  .kpi { background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px; }
  .kpi small { color:#64748b; display:block; font-size:11px; }
  .kpi strong { font-size:20px; font-variant-numeric:tabular-nums; }
  .bar { display:flex; flex-wrap:wrap; gap:6px; padding:12px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; margin-top:10px; }
  .blk { width:32px; height:32px; border-radius:6px; border:1px solid; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; }
  .HIT { background:#16a34a; color:#fff; border-color:#15803d; }
  .MISS { background:#dc2626; color:#fff; border-color:#b91c1c; }
  .PENDING { background:#cbd5e1; color:#1e293b; border-color:#94a3b8; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }
  th,td { text-align:left; padding:8px 6px; border-bottom:1px solid #f1f5f9; font-variant-numeric:tabular-nums; }
  th { color:#64748b; font-size:12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card row">
    <div>
      <h2>Bac Bo Quant Lab — Python Puro (Zero Dependências)</h2>
      <small style="color:#64748b">Motor estatístico + ML + Markov + SQLite local</small>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button class="btn btn-p" onclick="addOutcome('P')">Jogador (P)</button>
      <button class="btn btn-b" onclick="addOutcome('B')">Banca (B)</button>
      <button class="btn btn-t" onclick="addOutcome('T')">Empate (T)</button>
      <button class="btn btn-dark" onclick="importSample()">Carregar Amostra Bac Bo</button>
      <button class="btn btn-soft" onclick="runBt()">Backtesting</button>
      <button class="btn btn-soft" onclick="resetAll()">Limpar</button>
    </div>
  </div>

  <div class="card" id="engineCard">A carregar motor Python...</div>
  <div class="card" id="barCard"></div>
  <div class="card" id="tableCard"></div>
  <div class="card" id="btCard" style="display:none"></div>
</div>
<script>
let barLimit = 20;
let lastData = null;

async function api(url, method='GET', body=null) {
  const opt = { method, headers: { 'Content-Type': 'application/json' } };
  if (body) opt.body = JSON.stringify(body);
  const res = await fetch(url, opt);
  return await res.json();
}
async function load() {
  lastData = await api('/api/dashboard?bar_limit=' + barLimit);
  render();
}
async function addOutcome(o) { lastData = await api('/api/results', 'POST', { outcome: o }); render(); }
async function importSample() { lastData = await api('/api/import-sample', 'POST'); render(); }
async function resetAll() { lastData = await api('/api/reset', 'POST'); render(); }
async function runBt() {
  const bt = await api('/api/backtest', 'POST', { warmup: 25, max_steps: 100 });
  const el = document.getElementById('btCard');
  el.style.display = 'block';
  if (!bt.ok) { el.innerHTML = '<h3>Backtesting</h3><p>' + bt.message + '</p>'; return; }
  el.innerHTML = '<h3>Backtesting Walk-Forward (' + bt.steps_evaluated + ' passos)</h3>' +
    '<p><small>Referência Teórica Log Loss: ' + bt.baselines.theoretical_bac_bo.log_loss + ' · Brier: ' + bt.baselines.theoretical_bac_bo.brier_score + '</small></p>' +
    '<table><thead><tr><th>Estratégia</th><th>Avaliadas</th><th>Acertos</th><th>Taxa</th><th>Log Loss</th><th>Brier</th></tr></thead><tbody>' +
    bt.strategies.map(s => '<tr><td>' + s.strategy_name + '</td><td>' + s.evaluated + '</td><td>' + s.hits + '</td><td>' + s.hit_rate + '%</td><td>' + (s.log_loss ?? '—') + '</td><td>' + (s.brier_score ?? '—') + '</td></tr>').join('') +
    '</tbody></table>';
}

function showBlk(idx) {
  const b = lastData.visual_bar[idx];
  if (!b) return;
  document.getElementById('blkDetail').innerHTML =
    'Posição #' + b.position + ' · Sugerido: <b>' + b.suggested + '</b> · Real: <b>' + (b.actual ?? 'Pendente') +
    '</b> · Estratégia: ' + b.strategy + ' · Prob: ' + b.prob + '% · ' + new Date(b.created_at).toLocaleString();
}

function render() {
  const d = lastData;
  const e = d.ensemble;
  const p = d.performance;
  document.getElementById('engineCard').innerHTML =
    '<div class="row"><div><small style="color:#64748b">Posição #' + d.next_position + ' · Último: ' + (d.last_round ? d.last_round.outcome : 'Nenhum') + '</small><h1>INTELLIGENT PREDICTION ENGINE</h1></div><strong>Estado: ' + e.engine_status + '</strong></div>' +
    '<div class="grid4">' +
      '<div class="kpi"><small>Sugestão Principal</small><strong>' + e.suggestion + '</strong></div>' +
      '<div class="kpi"><small>Prob. P / B / T</small><strong>' + (e.probabilities.P*100).toFixed(1) + '% / ' + (e.probabilities.B*100).toFixed(1) + '% / ' + (e.probabilities.T*100).toFixed(1) + '%</strong></div>' +
      '<div class="kpi"><small>Confiança</small><strong>' + e.confidence_label + ' (' + (e.statistical_confidence*100).toFixed(0) + '%)</strong></div>' +
      '<div class="kpi"><small>Concordam / Discordam</small><strong>' + e.agreeing_count + ' / ' + e.disagreeing_count + '</strong></div>' +
    '</div><p style="margin:12px 0 0;font-size:13px;color:#475569">' + e.confidence_justification + '</p>';

  document.getElementById('barCard').innerHTML =
    '<div class="row"><h3>Barra Visual de Acertos e Erros</h3><div>' +
      [20,50,100].map(w => '<button class="btn ' + (barLimit===w?'btn-dark':'btn-soft') + '" onclick="barLimit=' + w + ';load()">' + w + '</button>').join(' ') +
    '</div></div>' +
    '<div class="grid4">' +
      '<div class="kpi"><small>Total / Avaliadas</small><strong>' + p.total_predictions + ' / ' + p.evaluated_predictions + '</strong></div>' +
      '<div class="kpi"><small>Acertos / Erros</small><strong>' + p.hits + '✓ / ' + p.misses + '✕</strong></div>' +
      '<div class="kpi"><small>Taxa de Acerto</small><strong>' + p.hit_rate + '%</strong></div>' +
      '<div class="kpi"><small>Melhor / Pior Seq.</small><strong>' + p.best_hit_streak + '✓ / ' + p.worst_miss_streak + '✕</strong></div>' +
    '</div>' +
    '<div class="bar">' +
      (d.visual_bar.length ? d.visual_bar.map((b, i) => '<button class="blk ' + b.status + '" onclick="showBlk(' + i + ')">' + (b.status==='HIT'?'✓':b.status==='MISS'?'✕':'•') + '</button>').join('') : '<small>Sem previsões ainda.</small>') +
    '</div><div id="blkDetail" style="margin-top:8px;font-size:12px;color:#475569">Clique num bloco para ver detalhes.</div>';

  document.getElementById('tableCard').innerHTML =
    '<h3>Desempenho Individual das Estratégias</h3>' +
    '<table><thead><tr><th>Estratégia</th><th>Previsões</th><th>Acertos</th><th>Erros</th><th>Taxa de Acerto</th><th>Log Loss</th><th>Brier</th></tr></thead><tbody>' +
    d.strategies.map(s => '<tr><td>' + s.strategy_name + '</td><td>' + s.evaluated_predictions + '</td><td>' + s.hits + '</td><td>' + s.misses + '</td><td><b>' + (s.evaluated_predictions?s.hit_rate+'%':'—') + '</b></td><td>' + (s.log_loss ?? '—') + '</td><td>' + (s.brier_score ?? '—') + '</td></tr>').join('') +
    '</tbody></table>';
}
load();
</script>
</body>
</html>
"""


def run_web_server(service: StandalonePredictionService, host: str = "127.0.0.1", port: int = 8080, open_browser: bool = True) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, data: Any, status: int = 200) -> None:
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                body = EMBEDDED_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/dashboard":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("bar_limit", ["100"])[0])
                self._send_json(service.get_dashboard(bar_limit=limit))
                return
            self._send_json({"detail": "Not found"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            try:
                if self.path == "/api/results":
                    self._send_json(service.ingest_result(body["outcome"], body.get("player_dice"), body.get("banker_dice")))
                elif self.path == "/api/import-sample":
                    self._send_json(service.import_sample())
                elif self.path == "/api/reset":
                    self._send_json(service.reset())
                elif self.path == "/api/backtest":
                    self._send_json(run_walk_forward_backtest(service.storage.get_outcomes(), body.get("warmup", 25), body.get("max_steps", 100)))
                else:
                    self._send_json({"detail": "Not found"}, 404)
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 400)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    url = f"http://{host}:{port}"
    print(f"\n[Bac Bo Quant Lab - Python Puro] Servidor ativo em: {url}")
    print("Pressione Ctrl+C para encerrar.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def run_cli(service: StandalonePredictionService) -> None:
    print("\n=== BAC BO QUANT LAB (PYTHON PURO - MODO TERMINAL) ===")
    print("Comandos: P / B / T | amostra | backtest | limpar | sair\n")
    while True:
        d = service.get_dashboard(bar_limit=20)
        e = d["ensemble"]
        p = d["performance"]
        bar = "".join("✓" if x["status"] == "HIT" else ("✕" if x["status"] == "MISS" else "•") for x in d["visual_bar"])
        print(f"[Posição #{d['next_position']}] Sugestão: {e['suggestion']} | Conf: {e['confidence_label']} | Acerto: {p['hit_rate']}% ({p['hits']}/{p['evaluated_predictions']})")
        print(f"Barra (últimas 20): [{bar}]")
        cmd = input("Resultado (P/B/T) ou comando > ").strip().lower()
        if cmd in ("sair", "exit", "q"):
            break
        elif cmd == "amostra":
            service.import_sample()
        elif cmd == "limpar":
            service.reset()
        elif cmd == "backtest":
            bt = run_walk_forward_backtest(service.storage.get_outcomes())
            print(json.dumps(bt, indent=2, ensure_ascii=False))
        elif cmd:
            try:
                service.ingest_result(cmd)
            except ValueError as exc:
                print(f"Erro: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motor Inteligente Bac Bo em Python Puro (sem dependências externas)")
    parser.add_argument("--cli", action="store_true", help="Executar em modo terminal interativo")
    parser.add_argument("--port", type=int, default=8080, help="Porta do servidor Web embutido")
    parser.add_argument("--no-browser", action="store_true", help="Não abrir navegador automaticamente")
    args = parser.parse_args()

    svc = StandalonePredictionService()
    if args.cli:
        run_cli(svc)
    else:
        run_web_server(svc, port=args.port, open_browser=not args.no_browser)
