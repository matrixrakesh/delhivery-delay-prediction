"""Reproducible synthetic hub and shipment dataset generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from delhivery_delay.config.settings import DataGenConfig
from delhivery_delay.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class MessyExportSpec:
    """Noise-injection parameters for simulating raw operational CSV exports."""

    seed: int
    n_missing: tuple[int, int, int, int]
    n_case: int
    n_sentinel: int
    n_dupes: int
    id_start: int


class SyntheticDataGenerator:
    """Generates reproducible synthetic hubs, historical shipments, and new shipments."""

    HUBS: ClassVar[list[tuple[str, str, str, int, int]]] = [
        ("HUB01", "Mumbai", "West", 1, 1500),
        ("HUB02", "Delhi", "North", 1, 1600),
        ("HUB03", "Bengaluru", "South", 1, 1450),
        ("HUB04", "Hyderabad", "South", 1, 1350),
        ("HUB05", "Chennai", "South", 1, 1300),
        ("HUB06", "Pune", "West", 1, 1250),
        ("HUB07", "Kolkata", "East", 1, 1200),
        ("HUB08", "Ahmedabad", "West", 1, 1150),
        ("HUB09", "Jaipur", "North", 2, 950),
        ("HUB10", "Lucknow", "North", 2, 900),
        ("HUB11", "Chandigarh", "North", 2, 850),
        ("HUB12", "Indore", "West", 2, 820),
        ("HUB13", "Nagpur", "West", 2, 780),
        ("HUB14", "Coimbatore", "South", 2, 740),
        ("HUB15", "Kochi", "South", 2, 700),
        ("HUB16", "Surat", "West", 2, 650),
        ("HUB17", "Patna", "East", 3, 520),
        ("HUB18", "Ranchi", "East", 3, 480),
        ("HUB19", "Guwahati", "East", 3, 450),
        ("HUB20", "Raipur", "East", 3, 420),
        ("HUB21", "Bhubaneswar", "East", 3, 390),
        ("HUB22", "Dehradun", "North", 3, 350),
        ("HUB23", "Siliguri", "East", 3, 310),
        ("HUB24", "Agartala", "East", 3, 270),
    ]
    DIST_MU: ClassVar[list[int]] = [180, 320, 480]
    DIST_SD: ClassVar[list[int]] = [50, 90, 150]
    STOPS_MU: ClassVar[list[int]] = [55, 70, 85]
    HUB_EFFECT: ClassVar[list[int]] = [0, 2, 4]
    OPERATING_TIER: ClassVar[dict[str, int]] = {"HUB07": 2, "HUB13": 3, "HUB15": 3, "HUB22": 2}
    BASE_HOURS: ClassVar[dict[str, int]] = {"Express": 10, "Standard": 28, "Economy": 58}

    def __init__(self, config: DataGenConfig | None = None) -> None:
        """Initialize generator with simulation configuration."""
        self.config = config or DataGenConfig()

    def build_hubs(self) -> pd.DataFrame:
        """Create the canonical 24-hub reference table."""
        return pd.DataFrame(
            self.HUBS,
            columns=["hub_id", "hub_city", "region", "hub_tier", "hub_daily_capacity"],
        )

    def simulate_clean(self, n_per_hub: int, seed: int) -> pd.DataFrame:
        """Simulate clean shipment records across all 24 hubs using isolated RNG."""
        rng = np.random.RandomState(seed)
        hubs = self.build_hubs()
        n = n_per_hub * len(hubs)
        op_tier = [self.OPERATING_TIER.get(h, t) for h, t in zip(hubs["hub_id"], hubs["hub_tier"])]
        tier = np.repeat(op_tier, n_per_hub) - 1
        hub_id = np.repeat(hubs["hub_id"].values, n_per_hub)

        distance = np.clip(
            rng.normal(np.array(self.DIST_MU)[tier], np.array(self.DIST_SD)[tier]), 15, 1500
        ).round(1)
        stops = np.clip(rng.normal(np.array(self.STOPS_MU)[tier], 10), 20, 140).round().astype(int)
        weight = np.clip(rng.lognormal(0.6, 0.7, n), 0.1, 40).round(2)
        value = rng.lognormal(7.0, 0.8, n).round().astype(int)
        service = rng.choice(["Express", "Standard", "Economy"], n, p=[0.2, 0.55, 0.25])
        pay = rng.choice(["Prepaid", "COD"], n, p=[0.6, 0.4])
        rain = (rng.rand(n) < 0.18).astype(int)
        day = rng.randint(0, 90, n)
        hour = rng.randint(6, 22, n)
        minute = rng.randint(0, 60, n)
        ts = (
            pd.Timestamp("2026-07-01")
            + pd.to_timedelta(day, unit="D")
            + pd.to_timedelta(hour * 60 + minute, unit="m")
        )
        sale = ((ts >= pd.Timestamp("2026-09-15")) & (ts < pd.Timestamp("2026-09-29"))).astype(int)
        weekend = (ts.day_of_week >= 5).astype(int)
        hours = (
            np.array([self.BASE_HOURS[s] for s in service])
            + 0.03 * distance
            + 0.10 * stops
            + np.array(self.HUB_EFFECT)[tier]
            + 0.12 * weight
            + 4 * rain
            + 7 * sale
            + 3 * (pay == "COD")
            + 2 * weekend
            + 3 * (hour >= 18)
            + 12 * sale * (service == "Express")
            + 8 * (distance > 400) * rain
            + rng.normal(0, 4, n)
        ).round(2)

        return pd.DataFrame(
            {
                "hub_id": hub_id,
                "service_type": service,
                "payment_mode": pay,
                "parcel_weight_kg": weight,
                "distance_km": distance,
                "declared_value": value,
                "n_stops": stops,
                "rain_flag": rain,
                "sale_event_flag": sale,
                "dispatch_time": ts,
                "label_print_batch": rng.randint(1000, 9999, n),
                "scanner_build_no": rng.randint(1, 40, n),
                "tape_roll_no": rng.randint(1, 500, n),
                "sticker_serial_mod": rng.uniform(0, 1, n).round(3),
                "shelf_slot_no": rng.randint(1, 300, n),
                "delivery_hours": hours,
            }
        )

    def inject_messiness(self, df: pd.DataFrame, spec: MessyExportSpec) -> pd.DataFrame:
        """Transform a clean table into a realistic messy export with gaps and duplicates."""
        rng = np.random.RandomState(spec.seed)
        messy = df.sample(frac=1.0, random_state=spec.seed).reset_index(drop=True)
        n = len(messy)
        messy.insert(0, "shipment_id", [f"SHP{spec.id_start + i}" for i in range(n)])
        messy["dispatch_time"] = messy["dispatch_time"].dt.strftime("%Y-%m-%d %H:%M")
        messy["declared_value"] = messy["declared_value"].map(lambda v: "\u20b9" + format(v, ","))

        missing_cols = [
            ("distance_km", spec.n_missing[0]),
            ("parcel_weight_kg", spec.n_missing[1]),
            ("declared_value", spec.n_missing[2]),
            ("payment_mode", spec.n_missing[3]),
        ]
        for col, count in missing_cols:
            if count > 0:
                messy.loc[rng.choice(n, count, replace=False), col] = np.nan

        if spec.n_case > 0:
            pick = rng.choice(n, spec.n_case, replace=False)
            shapes = rng.randint(0, 3, spec.n_case)
            for idx, shape in zip(pick, shapes):
                val = str(messy.at[idx, "service_type"])
                messy.at[idx, "service_type"] = [val.upper(), val.lower(), f"  {val} "][shape]

        if spec.n_sentinel > 0:
            messy.loc[rng.choice(n, spec.n_sentinel, replace=False), "parcel_weight_kg"] = 999.0

        if spec.n_dupes > 0:
            dupes = messy.iloc[rng.choice(n, spec.n_dupes, replace=False)]
            messy = pd.concat([messy, dupes], ignore_index=True)

        return messy

    def generate_all(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate ``(hubs, raw_shipments, new_shipments)`` DataFrames."""
        hubs = self.build_hubs()
        raw_clean = self.simulate_clean(
            self.config.train_shipments_per_hub, self.config.train_sim_seed
        )
        raw_shipments = self.inject_messiness(
            raw_clean,
            MessyExportSpec(
                seed=self.config.train_messy_seed,
                n_missing=(36, 24, 12, 18),
                n_case=120,
                n_sentinel=5,
                n_dupes=24,
                id_start=self.config.train_id_start,
            ),
        )
        new_clean = self.simulate_clean(
            self.config.new_shipments_per_hub, self.config.new_sim_seed
        )
        new_shipments = self.inject_messiness(
            new_clean,
            MessyExportSpec(
                seed=self.config.new_messy_seed,
                n_missing=(3, 2, 1, 2),
                n_case=6,
                n_sentinel=0,
                n_dupes=0,
                id_start=self.config.new_id_start,
            ),
        ).drop(columns=["delivery_hours"])

        logger.info(
            "Generated synthetic datasets",
            extra={
                "extra_fields": {
                    "hubs": len(hubs),
                    "raw_shipments": len(raw_shipments),
                    "new_shipments": len(new_shipments),
                }
            },
        )
        return hubs, raw_shipments, new_shipments
