"""Typed request and response schemas with validation for the prediction HTTP API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from delhivery_delay.core.exceptions import APIValidationError


@dataclass(frozen=True)
class ShipmentPredictionRequest:
    """Validated shipment payload for delay-risk scoring."""

    shipment_id: str
    hub_id: str
    service_type: str
    dispatch_time: str
    n_stops: int
    payment_mode: str | None = "Prepaid"
    parcel_weight_kg: float | None = None
    distance_km: float | None = None
    declared_value: str | float | int | None = None
    rain_flag: int = 0
    sale_event_flag: int = 0
    label_print_batch: int = 5000
    scanner_build_no: int = 10
    tape_roll_no: int = 100
    sticker_serial_mod: float = 0.5
    shelf_slot_no: int = 50

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShipmentPredictionRequest:
        """Validate and coerce an incoming JSON dictionary into a typed request."""
        if not isinstance(payload, dict):
            raise APIValidationError("Shipment payload must be a JSON object.")

        required = ("hub_id", "service_type", "dispatch_time", "n_stops")
        missing = [field for field in required if payload.get(field) is None]
        if missing:
            raise APIValidationError(f"Missing required field(s): {', '.join(missing)}")

        try:
            n_stops = int(payload["n_stops"])
            rain_raw = payload.get("rain_flag")
            sale_raw = payload.get("sale_event_flag")
            rain_flag = 0 if rain_raw is None else int(rain_raw)
            sale_event_flag = 0 if sale_raw is None else int(sale_raw)
            parcel_weight = (
                None if payload.get("parcel_weight_kg") is None else float(payload["parcel_weight_kg"])
            )
            distance_km = (
                None if payload.get("distance_km") is None else float(payload["distance_km"])
            )
            label_print_batch = int(
                5000 if payload.get("label_print_batch") is None else payload["label_print_batch"]
            )
            scanner_build_no = int(
                10 if payload.get("scanner_build_no") is None else payload["scanner_build_no"]
            )
            tape_roll_no = int(
                100 if payload.get("tape_roll_no") is None else payload["tape_roll_no"]
            )
            sticker_serial_mod = float(
                0.5 if payload.get("sticker_serial_mod") is None else payload["sticker_serial_mod"]
            )
            shelf_slot_no = int(
                50 if payload.get("shelf_slot_no") is None else payload["shelf_slot_no"]
            )
        except (TypeError, ValueError) as exc:
            raise APIValidationError(f"Invalid numeric field value: {exc}") from exc

        if n_stops <= 0:
            raise APIValidationError("'n_stops' must be greater than 0.")

        declared = payload.get("declared_value")
        if declared is not None and not isinstance(declared, str):
            declared = str(declared)

        return cls(
            shipment_id=str(payload.get("shipment_id") or "API-SHP-1"),
            hub_id=str(payload["hub_id"]),
            service_type=str(payload["service_type"]),
            dispatch_time=str(payload["dispatch_time"]),
            n_stops=n_stops,
            payment_mode=(
                None if payload.get("payment_mode") is None else str(payload["payment_mode"])
            ),
            parcel_weight_kg=parcel_weight,
            distance_km=distance_km,
            declared_value=declared,
            rain_flag=rain_flag,
            sale_event_flag=sale_event_flag,
            label_print_batch=label_print_batch,
            scanner_build_no=scanner_build_no,
            tape_roll_no=tape_roll_no,
            sticker_serial_mod=sticker_serial_mod,
            shelf_slot_no=shelf_slot_no,
        )

    def to_raw_row(self) -> dict[str, Any]:
        """Convert request into a raw DataFrame-compatible row dictionary."""
        return {
            "shipment_id": self.shipment_id,
            "hub_id": self.hub_id,
            "service_type": self.service_type,
            "payment_mode": np.nan if self.payment_mode is None else self.payment_mode,
            "parcel_weight_kg": np.nan if self.parcel_weight_kg is None else self.parcel_weight_kg,
            "distance_km": np.nan if self.distance_km is None else self.distance_km,
            "declared_value": np.nan if self.declared_value is None else self.declared_value,
            "n_stops": self.n_stops,
            "rain_flag": self.rain_flag,
            "sale_event_flag": self.sale_event_flag,
            "dispatch_time": self.dispatch_time,
            "label_print_batch": self.label_print_batch,
            "scanner_build_no": self.scanner_build_no,
            "tape_roll_no": self.tape_roll_no,
            "sticker_serial_mod": self.sticker_serial_mod,
            "shelf_slot_no": self.shelf_slot_no,
        }

    @classmethod
    def to_dataframe(cls, items: list[ShipmentPredictionRequest]) -> pd.DataFrame:
        """Convert a list of requests into a pandas DataFrame."""
        return pd.DataFrame([item.to_raw_row() for item in items])


@dataclass(frozen=True)
class PredictionResponse:
    """Single shipment scoring response payload."""

    shipment_id: str
    hub_id: str
    segment: str
    delay_probability: float
    flagged: bool
    action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchPredictionResponse:
    """Batch shipment scoring response payload."""

    count: int
    flagged_count: int
    predictions: list[PredictionResponse]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "flagged_count": self.flagged_count,
            "predictions": [item.to_dict() for item in self.predictions],
        }
