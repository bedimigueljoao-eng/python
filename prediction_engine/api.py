"""
FastAPI REST Interface for the Bac Bo Intelligent Prediction Engine.
Designed for both the React analytics dashboard and Android client integration.
Zero API keys or credentials are hardcoded or transmitted to mobile clients.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .prediction_service import PredictionService

app = FastAPI(
    title="Bac Bo Intelligent Prediction Engine API",
    version="1.0.0",
    description="API estatística multiestratégia, Machine Learning, backtesting walk-forward e auditoria de previsões.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = PredictionService()


class NewResultRequest(BaseModel):
    outcome: str = Field(..., description="P (Jogador), B (Banca) ou T (Empate)")
    player_dice: Optional[int] = Field(None, ge=2, le=12)
    banker_dice: Optional[int] = Field(None, ge=2, le=12)
    source: str = Field("manual", max_length=64)


class BulkImportRequest(BaseModel):
    sequence: str = Field(..., description="Sequência separada por espaços/vírgulas ou compacta ex: PPBTB")
    source: str = Field("import", max_length=64)
    generate_sequential_predictions: bool = True


class CorrectRoundRequest(BaseModel):
    new_outcome: str = Field(..., description="Novo resultado corrigido (P, B ou T)")
    reason: str = Field("Correção auditável", max_length=256)


class BacktestRequest(BaseModel):
    warmup: int = Field(25, ge=15, le=200)
    max_steps: int = Field(120, ge=10, le=500)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "engine": "python-prediction-engine", "version": "1.0.0"}


@app.get("/api/dashboard")
def get_dashboard(bar_limit: int = Query(100, ge=10, le=200)):
    return service.get_dashboard_state(bar_limit=bar_limit)


@app.post("/api/results")
def post_result(payload: NewResultRequest):
    try:
        return service.ingest_result(
            outcome=payload.outcome,
            player_dice=payload.player_dice,
            banker_dice=payload.banker_dice,
            source=payload.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/results/bulk")
def post_bulk_results(payload: BulkImportRequest):
    try:
        return service.ingest_bulk(
            raw_text_or_list=payload.sequence,
            source=payload.source,
            generate_sequential_predictions=payload.generate_sequential_predictions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/results/import-sample")
def import_bac_bo_sample():
    return service.import_screenshot_sample()


@app.post("/api/results/{position}/correct")
def correct_round(position: int, payload: CorrectRoundRequest):
    try:
        return service.correct_history(
            position=position,
            new_outcome=payload.new_outcome,
            reason=payload.reason,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/backtest")
def execute_backtest(payload: BacktestRequest):
    return service.run_backtest(warmup=payload.warmup, max_steps=payload.max_steps)


@app.get("/api/predictions")
def list_predictions(
    strategy_id: Optional[str] = None,
    include_superseded: bool = False,
    limit: int = Query(100, ge=1, le=500),
):
    return {
        "predictions": service.storage.get_predictions(
            strategy_id=strategy_id,
            include_superseded=include_superseded,
            limit=limit,
        ),
        "revisions": service.storage.get_revisions(),
    }


@app.post("/api/reset")
def reset_engine():
    return {"dashboard": service.reset_session()}
