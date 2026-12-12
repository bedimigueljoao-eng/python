"""
Model Registry for persisting trained scikit-learn/XGBoost artifacts via joblib
alongside version metadata and out-of-sample validation statistics.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib


class ModelRegistry:
    def __init__(self, models_dir: Optional[str] = None) -> None:
        base_dir = Path(models_dir or os.environ.get("PREDICTION_MODELS_DIR", "data/models"))
        base_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = base_dir
        self.manifest_path = base_dir / "registry_manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest({})

    def _read_manifest(self) -> Dict[str, Any]:
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_manifest(self, data: Dict[str, Any]) -> None:
        self.manifest_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def save_model(
        self,
        model_id: str,
        estimator: Any,
        version: str,
        trained_on_count: int,
        oos_metrics: Dict[str, Any],
    ) -> str:
        artifact_path = self.models_dir / f"{model_id}.joblib"
        joblib.dump(estimator, artifact_path)
        manifest = self._read_manifest()
        manifest[model_id] = {
            "model_id": model_id,
            "version": version,
            "artifact_path": str(artifact_path),
            "trained_on_count": trained_on_count,
            "oos_metrics": oos_metrics,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_manifest(manifest)
        return str(artifact_path)

    def load_model(self, model_id: str) -> Optional[Any]:
        artifact_path = self.models_dir / f"{model_id}.joblib"
        if not artifact_path.exists():
            return None
        try:
            return joblib.load(artifact_path)
        except Exception:
            return None

    def get_manifest(self) -> Dict[str, Any]:
        return self._read_manifest()

    def clear(self) -> None:
        for p in self.models_dir.glob("*.joblib"):
            p.unlink(missing_ok=True)
        self._write_manifest({})
