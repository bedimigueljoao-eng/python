"""
Data validation, normalization, causal feature extraction, and SQLite persistence
for the Bac Bo Intelligent Prediction Engine.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

OUTCOMES: Tuple[str, str, str] = ("P", "B", "T")
OUTCOME_TO_IDX: Dict[str, int] = {"P": 0, "B": 1, "T": 2}
IDX_TO_OUTCOME: Dict[int, str] = {0: "P", 1: "B", 2: "T"}

OUTCOME_LABELS: Dict[str, str] = {
    "P": "Jogador (P)",
    "B": "Banca (B)",
    "T": "Empate (T)",
}

# Exact theoretical probabilities for Bac Bo (two 6-sided dice for Player vs two for Banker)
THEORETICAL_PROBS: Dict[str, float] = {
    "P": 575.0 / 1296.0,
    "B": 575.0 / 1296.0,
    "T": 146.0 / 1296.0,
}

NO_SUGGESTION = "SEM SUGESTÃO CONFIÁVEL"

# Sequence extracted from the Bac Bo Ao Vivo Bead Road screenshot (6-row columns, top-to-bottom, left-to-right)
# Used ONLY when explicitly requested by the user as a sample dataset import.
SCREENSHOT_BAC_BO_SAMPLE: List[str] = [
    # Col 1
    "P", "P", "P", "T", "B", "B",
    # Col 2
    "B", "B", "B", "T", "B", "B",
    # Col 3
    "P", "B", "B", "P", "B", "B",
    # Col 4
    "P", "P", "P", "B", "P", "P",
    # Col 5
    "P", "T", "T", "T", "P", "B",
    # Col 6
    "P", "P", "B", "B", "P", "P",
    # Col 7
    "B", "P", "P", "B", "B", "B",
    # Col 8
    "T", "P", "P", "B", "P", "B",
    # Col 9
    "P", "P", "P", "B", "T", "B",
    # Col 10
    "P", "P", "P", "B", "B", "P",
    # Col 11
    "P", "B", "P", "P", "T", "B",
    # Col 12
    "P", "P", "P", "P", "T", "P",
    # Col 13
    "P", "P", "T", "B", "B", "P",
    # Col 14
    "B", "P", "P", "P", "B", "P",
    # Col 15
    "B", "B", "B", "B", "B", "T",
    # Col 16
    "B", "B", "B", "P", "P", "P",
    # Col 17
    "B", "T", "B", "P", "B", "P",
    # Col 18
    "B", "B", "P", "P", "B", "P",
    # Col 19
    "P", "B", "P", "P", "T", "P",
]

_ALIAS_MAP: Dict[str, str] = {
    "P": "P",
    "PLAYER": "P",
    "JOGADOR": "P",
    "J": "P",
    "BLUE": "P",
    "AZUL": "P",
    "B": "B",
    "BANKER": "B",
    "BANCA": "B",
    "RED": "B",
    "VERMELHO": "B",
    "V": "B",
    "T": "T",
    "TIE": "T",
    "EMPATE": "T",
    "E": "T",
    "YELLOW": "T",
    "GOLD": "T",
    "AMARELO": "T",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_outcome(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Resultado inválido: {raw!r}")
    token = raw.strip().upper()
    if token in _ALIAS_MAP:
        return _ALIAS_MAP[token]
    raise ValueError(
        f"Resultado não reconhecido '{raw}'. Valores aceites: P (Jogador), B (Banca), T (Empate)."
    )


def parse_bulk_outcomes(raw_text: str) -> List[str]:
    """Parse comma, whitespace, semicolon, or compact string sequences like 'P P B T' or 'PPBTB'."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Texto de entrada vazio.")
    stripped = raw_text.strip()
    # Check if compact sequence of P/B/T only
    compact = re.sub(r"[\s,;|\n\r\t]+", "", stripped).upper()
    if compact and all(ch in ("P", "B", "T") for ch in compact) and len(compact) > 1 and not any(
        sep in stripped for sep in (",", ";", " ", "\n", "|")
    ):
        return list(compact)

    tokens = [t for t in re.split(r"[\s,;|\n\r\t]+", stripped) if t.strip()]
    return [normalize_outcome(t) for t in tokens]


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
    historical_metrics: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_probs(probs: Dict[str, float]) -> Dict[str, float]:
    cleaned = {k: max(float(probs.get(k, 0.0)), 1e-9) for k in OUTCOMES}
    total = sum(cleaned.values())
    if total <= 0:
        return dict(THEORETICAL_PROBS)
    return {k: round(cleaned[k] / total, 6) for k in OUTCOMES}


def build_causal_feature_vector(history: Sequence[str]) -> np.ndarray:
    """
    Build a strictly causal feature vector for predicting the NEXT outcome (at position len(history))
    using ONLY observations inside `history`. Zero future leakage.
    """
    n = len(history)
    if n == 0:
        return np.zeros(24, dtype=np.float64)

    arr = np.array([OUTCOME_TO_IDX[x] for x in history], dtype=np.int64)

    # Full-history frequencies
    full_counts = np.bincount(arr, minlength=3).astype(np.float64)
    full_freq = full_counts / max(n, 1)

    # Rolling window frequencies (5, 10, 20, 50)
    def win_freq(w: int) -> np.ndarray:
        sub = arr[-w:] if n >= w else arr
        c = np.bincount(sub, minlength=3).astype(np.float64)
        return c / max(len(sub), 1)

    f5 = win_freq(5)
    f10 = win_freq(10)
    f20 = win_freq(20)
    f50 = win_freq(50)

    # Last 3 one-hot-ish numeric encodings + exact last outcome
    last1 = arr[-1]
    last_onehot = [1.0 if last1 == i else 0.0 for i in range(3)]

    # Current consecutive streak length (normalized)
    streak_len = 1
    for i in range(n - 2, -1, -1):
        if arr[i] == last1:
            streak_len += 1
        else:
            break
    streak_norm = min(streak_len, 12) / 12.0

    # Alternation rate in last 10 and last 20
    def alt_rate(w: int) -> float:
        sub = arr[-w:] if n >= w else arr
        if len(sub) < 2:
            return 0.5
        return float(np.mean(sub[1:] != sub[:-1]))

    alt10 = alt_rate(10)
    alt20 = alt_rate(20)

    # Conditional transition probs given last1 (Laplace smoothed)
    trans_counts = np.ones(3, dtype=np.float64)  # Laplace alpha=1
    for i in range(n - 1):
        if arr[i] == last1:
            trans_counts[arr[i + 1]] += 1.0
    trans_probs = trans_counts / np.sum(trans_counts)

    # Shannon entropy of last 20 window
    p20 = np.clip(f20, 1e-9, 1.0)
    entropy20 = float(-np.sum(p20 * np.log2(p20)) / np.log2(3.0))

    # Delta between recent 10 and full history
    shift_p = float(f10[0] - full_freq[0])
    shift_b = float(f10[1] - full_freq[1])

    features = np.array(
        [
            full_freq[0], full_freq[1], full_freq[2],
            f5[0], f5[1], f5[2],
            f10[0], f10[1], f10[2],
            f20[0], f20[1], f20[2],
            f50[0], f50[1],
            last_onehot[0], last_onehot[1], last_onehot[2],
            streak_norm,
            alt10,
            alt20,
            trans_probs[0], trans_probs[1],
            entropy20,
            shift_p - shift_b,
        ],
        dtype=np.float64,
    )
    return features


def build_supervised_dataset(
    history: Sequence[str], min_prefix: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create strictly causal (X, y) samples where X[i] uses ONLY history[:t]
    to predict y[i] = history[t].
    """
    n = len(history)
    if n <= min_prefix:
        return np.empty((0, 24), dtype=np.float64), np.empty((0,), dtype=np.int64)

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    for t in range(min_prefix, n):
        X_rows.append(build_causal_feature_vector(history[:t]))
        y_rows.append(OUTCOME_TO_IDX[history[t]])

    return np.vstack(X_rows), np.array(y_rows, dtype=np.int64)


class EngineStorage:
    """Thread-safe SQLite persistence for round history, immutable predictions, and audit revisions."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        default_dir = Path(os.environ.get("PREDICTION_DATA_DIR", "data"))
        default_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path or (default_dir / "prediction_engine.db"))
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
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

                CREATE INDEX IF NOT EXISTS idx_predictions_pos_strat
                ON predictions (position, strategy_id, superseded_by_revision);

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
            rows = conn.execute(
                "SELECT * FROM rounds ORDER BY position ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_outcomes_list(self) -> List[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT outcome FROM rounds ORDER BY position ASC"
            ).fetchall()
            return [str(r["outcome"]) for r in rows]

    def get_rounds_dataframe(self) -> pd.DataFrame:
        rounds = self.get_rounds()
        if not rounds:
            return pd.DataFrame(
                columns=["position", "outcome", "player_dice", "banker_dice", "source", "created_at"]
            )
        return pd.DataFrame(rounds)

    def append_round(
        self,
        outcome: str,
        player_dice: Optional[int] = None,
        banker_dice: Optional[int] = None,
        source: str = "manual",
    ) -> Dict[str, Any]:
        norm = normalize_outcome(outcome)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(position), 0) AS max_pos FROM rounds").fetchone()
            next_pos = int(row["max_pos"]) + 1
            conn.execute(
                """
                INSERT INTO rounds (position, outcome, player_dice, banker_dice, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (next_pos, norm, player_dice, banker_dice, source, now),
            )
            return {
                "position": next_pos,
                "outcome": norm,
                "player_dice": player_dice,
                "banker_dice": banker_dice,
                "source": source,
                "created_at": now,
                "is_corrected": 0,
            }

    def save_prediction(
        self,
        position: int,
        model_version: str,
        strategy_id: str,
        strategy_name: str,
        suggested_outcome: str,
        probabilities: Dict[str, float],
        confidence: float,
        confidence_label: str,
        sufficient_evidence: bool,
        strategies_snapshot: Dict[str, Any],
    ) -> str:
        """
        Save an immutable prediction record for `position` + `strategy_id`.
        If an active (non-superseded) prediction already exists for this exact position & strategy,
        do NOT overwrite it — return existing id to enforce immutability.
        """
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM predictions
                WHERE position = ? AND strategy_id = ? AND superseded_by_revision = 0
                """,
                (position, strategy_id),
            ).fetchone()
            if existing:
                return str(existing["id"])

            pred_id = str(uuid.uuid4())
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO predictions (
                    id, position, created_at, model_version, strategy_id, strategy_name,
                    suggested_outcome, prob_p, prob_b, prob_t, confidence, confidence_label,
                    sufficient_evidence, strategies_snapshot_json, actual_outcome,
                    evaluation_status, is_correct, evaluated_at, superseded_by_revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'PENDING', NULL, NULL, 0)
                """,
                (
                    pred_id,
                    position,
                    now,
                    model_version,
                    strategy_id,
                    strategy_name,
                    suggested_outcome,
                    float(probabilities["P"]),
                    float(probabilities["B"]),
                    float(probabilities["T"]),
                    float(confidence),
                    confidence_label,
                    1 if sufficient_evidence else 0,
                    json.dumps(strategies_snapshot, ensure_ascii=False),
                ),
            )
            return pred_id

    def evaluate_pending_for_position(self, position: int, actual_outcome: str) -> List[Dict[str, Any]]:
        """
        Compare pending predictions for `position` against `actual_outcome`.
        Once evaluated, predictions remain permanently recorded as HIT or MISS (never altered).
        """
        norm = normalize_outcome(actual_outcome)
        now = utc_now_iso()
        evaluated: List[Dict[str, Any]] = []
        with self._lock, self._connect() as conn:
            pending_rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE position = ? AND evaluation_status = 'PENDING' AND superseded_by_revision = 0
                """,
                (position,),
            ).fetchall()

            for row in pending_rows:
                suggested = str(row["suggested_outcome"])
                if suggested == NO_SUGGESTION:
                    status = "ABSTAINED"
                    is_correct = None
                elif suggested == norm:
                    status = "HIT"
                    is_correct = 1
                else:
                    status = "MISS"
                    is_correct = 0

                conn.execute(
                    """
                    UPDATE predictions
                    SET actual_outcome = ?, evaluation_status = ?, is_correct = ?, evaluated_at = ?
                    WHERE id = ? AND evaluation_status = 'PENDING'
                    """,
                    (norm, status, is_correct, now, row["id"]),
                )
                d = dict(row)
                d["actual_outcome"] = norm
                d["evaluation_status"] = status
                d["is_correct"] = is_correct
                d["evaluated_at"] = now
                evaluated.append(d)

        return evaluated

    def correct_round_outcome(
        self, position: int, new_outcome: str, reason: str
    ) -> Dict[str, Any]:
        """
        Correct a historical result while preserving the original prediction records intact
        via audit_revisions and superseded_by_revision audit trails.
        """
        norm_new = normalize_outcome(new_outcome)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            round_row = conn.execute(
                "SELECT * FROM rounds WHERE position = ?", (position,)
            ).fetchone()
            if not round_row:
                raise ValueError(f"Posição {position} não encontrada no histórico.")

            old_outcome = str(round_row["outcome"])
            if old_outcome == norm_new:
                raise ValueError("O novo resultado é igual ao resultado atualmente registado.")

            # Identify affected predictions (at position and subsequent positions)
            affected_rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE position >= ? AND superseded_by_revision = 0
                ORDER BY position ASC
                """,
                (position,),
            ).fetchall()

            prior_records = [dict(r) for r in affected_rows]
            affected_ids = [str(r["id"]) for r in affected_rows]

            # Mark affected old records as superseded (preserved permanently in DB)
            if affected_ids:
                placeholders = ",".join("?" for _ in affected_ids)
                conn.execute(
                    f"UPDATE predictions SET superseded_by_revision = 1 WHERE id IN ({placeholders})",
                    affected_ids,
                )

            # Update round outcome with correction flag
            conn.execute(
                """
                UPDATE rounds
                SET outcome = ?, updated_at = ?, is_corrected = 1
                WHERE position = ?
                """,
                (norm_new, now, position),
            )

            rev_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO audit_revisions (
                    revision_id, position, old_outcome, new_outcome, reason,
                    affected_prediction_ids_json, prior_records_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id,
                    position,
                    old_outcome,
                    norm_new,
                    reason.strip() or "Correção manual de histórico",
                    json.dumps(affected_ids),
                    json.dumps(prior_records, ensure_ascii=False),
                    now,
                ),
            )

            return {
                "revision_id": rev_id,
                "position": position,
                "old_outcome": old_outcome,
                "new_outcome": norm_new,
                "affected_predictions_count": len(affected_ids),
                "created_at": now,
            }

    def get_predictions(
        self,
        strategy_id: Optional[str] = None,
        include_superseded: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: List[Any] = []
        if not include_superseded:
            query += " AND superseded_by_revision = 0"
        if strategy_id:
            query += " AND strategy_id = ?"
            params.append(strategy_id)
        query += " ORDER BY position DESC, created_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_revisions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_revisions ORDER BY created_at DESC"
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["affected_prediction_ids"] = json.loads(d.pop("affected_prediction_ids_json"))
                d["prior_records_count"] = len(json.loads(d.pop("prior_records_json")))
                result.append(d)
            return result

    def get_adaptive_weights(self) -> Optional[Dict[str, float]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT weights_json FROM adaptive_state WHERE id = 1").fetchone()
            if not row:
                return None
            return json.loads(str(row["weights_json"]))

    def save_adaptive_weights(self, weights: Dict[str, float]) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adaptive_state (id, weights_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET weights_json = excluded.weights_json, updated_at = excluded.updated_at
                """,
                (json.dumps(weights), now),
            )

    def clear_all(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM predictions;
                DELETE FROM rounds;
                DELETE FROM audit_revisions;
                DELETE FROM adaptive_state;
                """
            )
