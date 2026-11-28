"""Framework-agnostic HTTP API router handling health, segments, and prediction endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from delhivery_delay.api.schemas import (
    BatchPredictionResponse,
    PredictionResponse,
    ShipmentPredictionRequest,
)
from delhivery_delay.config.settings import AppSettings
from delhivery_delay.core.exceptions import (
    APIValidationError,
    DataValidationError,
    DelhiveryDelayError,
    ModelNotFoundError,
)
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.inference.predictor import DelayPredictor
from delhivery_delay.pipeline.orchestrator import DelayPredictionPipeline

logger = get_logger(__name__)

RouteHandler = Callable[[dict[str, Any] | None], tuple[int, dict[str, Any]]]


@dataclass(frozen=True)
class APIResponse:
    """Normalized HTTP response returned by ``APIRouter.dispatch``."""

    status_code: int
    body: dict[str, Any]


class APIRouter:
    """Maps HTTP method + path routes to typed domain handlers with uniform error handling."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        predictor: DelayPredictor | None = None,
        pipeline: DelayPredictionPipeline | None = None,
        repository: CSVDataRepository | None = None,
    ) -> None:
        self.settings = settings or AppSettings.get_instance()
        self.predictor = predictor or DelayPredictor(self.settings)
        self.pipeline = pipeline or DelayPredictionPipeline(self.settings)
        self.repository = repository or CSVDataRepository()
        self._routes: dict[tuple[str, str], RouteHandler] = {
            ("GET", "/health"): self._handle_health,
            ("GET", "/segments"): self._handle_segments,
            ("POST", "/predict"): self._handle_predict,
            ("POST", "/predict/batch"): self._handle_predict_batch,
            ("POST", "/pipeline/run"): self._handle_pipeline_run,
        }

    def dispatch(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> APIResponse:
        """Dispatch an HTTP request to its registered handler and map domain exceptions."""
        normalized_path = path.split("?", maxsplit=1)[0].rstrip("/") or "/"
        handler = self._routes.get((method.upper(), normalized_path))
        if handler is None:
            return APIResponse(
                status_code=404,
                body={"error": "Not Found", "detail": f"No route for {method} {normalized_path}"},
            )

        try:
            status_code, body = handler(payload)
            return APIResponse(status_code=status_code, body=body)
        except APIValidationError as exc:
            return APIResponse(status_code=exc.status_code, body={"error": str(exc)})
        except DataValidationError as exc:
            return APIResponse(status_code=422, body={"error": str(exc)})
        except ModelNotFoundError as exc:
            return APIResponse(status_code=503, body={"error": str(exc)})
        except DelhiveryDelayError as exc:
            logger.exception("Domain error in API handler")
            return APIResponse(status_code=500, body={"error": str(exc)})
        except Exception as exc:
            logger.exception("Unexpected error in API handler")
            return APIResponse(status_code=500, body={"error": f"Internal server error: {exc}"})

    def _handle_health(self, _: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        model_ready = self.settings.paths.model_pkl.exists()
        return 200, {
            "status": "ok",
            "environment": self.settings.environment,
            "model_ready": model_ready,
        }

    def _handle_segments(self, _: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        segments_path = self.settings.paths.outputs_dir / "hub_segments.csv"
        if not segments_path.exists():
            raise ModelNotFoundError("Hub segments file not found. Run training pipeline first.")
        df = self.repository.read(segments_path)
        return 200, {"count": len(df), "segments": df.to_dict(orient="records")}

    def _handle_predict(self, payload: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        if payload is None:
            raise APIValidationError("Request body is required.")
        req = ShipmentPredictionRequest.from_dict(payload)
        scored = self.predictor.predict_dataframe(ShipmentPredictionRequest.to_dataframe([req]))
        row = scored.iloc[0]
        response = PredictionResponse(
            shipment_id=str(row["shipment_id"]),
            hub_id=str(row["hub_id"]),
            segment=str(row["segment"]),
            delay_probability=float(row["delay_probability"]),
            flagged=bool(row["flagged"]),
            action=str(row["action"]),
        )
        return 200, response.to_dict()

    def _handle_predict_batch(self, payload: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("shipments"), list):
            raise APIValidationError("Payload must be a JSON object with a 'shipments' list.")
        raw_items = payload["shipments"]
        if not raw_items:
            raise APIValidationError("'shipments' list must not be empty.")

        requests = [ShipmentPredictionRequest.from_dict(item) for item in raw_items]
        scored = self.predictor.predict_dataframe(ShipmentPredictionRequest.to_dataframe(requests))
        predictions = [
            PredictionResponse(
                shipment_id=str(row["shipment_id"]),
                hub_id=str(row["hub_id"]),
                segment=str(row["segment"]),
                delay_probability=float(row["delay_probability"]),
                flagged=bool(row["flagged"]),
                action=str(row["action"]),
            )
            for _, row in scored.iterrows()
        ]
        response = BatchPredictionResponse(
            count=len(predictions),
            flagged_count=sum(1 for p in predictions if p.flagged),
            predictions=predictions,
        )
        return 200, response.to_dict()

    def _handle_pipeline_run(self, payload: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        regenerate = bool(payload.get("regenerate_data", False)) if isinstance(payload, dict) else False
        summary = self.pipeline.run_all() if regenerate else self.pipeline.run_training()
        self.predictor.load_dependencies(force_reload=True)
        return 200, {"status": "completed", "summary": summary.to_dict()}
