"""Application configuration management using immutable dataclasses and a Singleton provider."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from delhivery_delay.core.exceptions import ConfigurationError


def _resolve_project_root() -> Path:
    """Resolve project root either from env override or relative to package location."""
    env_base = os.getenv("DELHIVERY_BASE_DIR")
    if env_base:
        return Path(env_base).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def _load_dotenv(env_path: Path) -> None:
    """Populate ``os.environ`` from a ``.env`` file without overwriting existing variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _resolve_dir(base_dir: Path, env_var: str, default_subdir: str) -> Path:
    raw = os.getenv(env_var, default_subdir)
    candidate = Path(raw).expanduser()
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths for raw/processed data, serialized models, and evaluation outputs."""

    base_dir: Path
    data_dir: Path
    models_dir: Path
    outputs_dir: Path

    @property
    def hubs_csv(self) -> Path:
        return self.data_dir / "hubs.csv"

    @property
    def raw_shipments_csv(self) -> Path:
        return self.data_dir / "raw_shipments.csv"

    @property
    def new_shipments_csv(self) -> Path:
        return self.data_dir / "new_shipments.csv"

    @property
    def modelling_table_csv(self) -> Path:
        return self.data_dir / "modelling_table.csv"

    @property
    def model_pkl(self) -> Path:
        return self.models_dir / "delay_model.pkl"

    @property
    def threshold_csv(self) -> Path:
        return self.models_dir / "delay_threshold.csv"

    @property
    def feature_order_csv(self) -> Path:
        return self.models_dir / "feature_order.csv"

    @property
    def impute_values_csv(self) -> Path:
        return self.models_dir / "impute_values.csv"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (self.data_dir, self.models_dir, self.outputs_dir):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SchemaConfig:
    """Canonical feature definitions, promised SLA hours, and preprocessing constants."""

    promised_hours: dict[str, int] = field(
        default_factory=lambda: {"Express": 36, "Standard": 60, "Economy": 96}
    )
    features: tuple[str, ...] = (
        "promised_hours",
        "distance_km",
        "parcel_weight_kg",
        "log_declared_value",
        "n_stops",
        "rain_flag",
        "sale_event_flag",
        "is_cod",
        "is_weekend",
        "dispatch_hour",
        "hub_tier",
        "hub_daily_capacity",
        "label_print_batch",
        "scanner_build_no",
        "tape_roll_no",
        "sticker_serial_mod",
        "shelf_slot_no",
    )
    noise_columns: tuple[str, ...] = (
        "label_print_batch",
        "scanner_build_no",
        "tape_roll_no",
        "sticker_serial_mod",
        "shelf_slot_no",
    )
    median_columns: tuple[str, ...] = (
        "distance_km",
        "parcel_weight_kg",
        "declared_value_inr",
    )
    required_raw_columns: tuple[str, ...] = (
        "shipment_id",
        "hub_id",
        "service_type",
        "payment_mode",
        "parcel_weight_kg",
        "distance_km",
        "declared_value",
        "n_stops",
        "rain_flag",
        "sale_event_flag",
        "dispatch_time",
    )
    required_hub_columns: tuple[str, ...] = (
        "hub_id",
        "hub_city",
        "region",
        "hub_tier",
        "hub_daily_capacity",
    )
    sentinel_weight_threshold_kg: float = 100.0


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters, split ratios, and selection criteria for ML experiments."""

    random_state: int = 42
    temp_split_size: float = 0.30
    test_within_temp_size: float = 0.50
    cv_folds: int = 5
    select_k: int = 7
    recall_target: float = 0.80
    n_clusters: int = 3
    kmeans_n_init: int = 10
    tree_depth_candidates: tuple[int | None, ...] = (1, 2, 3, 4, 6, 8, 12, None)
    clf_tree_depth_candidates: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10)
    gb_learning_rates: tuple[float, ...] = (0.01, 0.1, 1.0)
    select_k_candidates: tuple[int, ...] = (5, 7, 10, 12, 17)
    threshold_candidates: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    rf_param_grid: dict[str, list[int]] = field(
        default_factory=lambda: {
            "n_estimators": [50, 100, 150],
            "max_depth": [4, 6, 8],
            "min_samples_leaf": [1, 5, 10],
        }
    )


@dataclass(frozen=True)
class DataGenConfig:
    """Deterministic simulation parameters matching the baseline capstone benchmark."""

    train_shipments_per_hub: int = 50
    train_sim_seed: int = 2604
    train_messy_seed: int = 7
    train_id_start: int = 10001
    new_shipments_per_hub: int = 2
    new_sim_seed: int = 99
    new_messy_seed: int = 8
    new_id_start: int = 90001


@dataclass(frozen=True)
class APIConfig:
    """HTTP API server binding and runtime settings."""

    host: str = "127.0.0.1"
    port: int = 8000


@dataclass(frozen=True)
class AppSettings:
    """Root application configuration container with thread-safe Singleton access."""

    environment: str
    log_level: str
    log_format: str
    paths: PathConfig
    schema: SchemaConfig = field(default_factory=SchemaConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data_gen: DataGenConfig = field(default_factory=DataGenConfig)
    api: APIConfig = field(default_factory=APIConfig)

    _instance: ClassVar[AppSettings | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> AppSettings:
        """Build an ``AppSettings`` instance from environment variables and optional ``.env``."""
        resolved_base = base_dir.expanduser().resolve() if base_dir else _resolve_project_root()
        _load_dotenv(resolved_base / ".env")
        try:
            random_state = int(os.getenv("DELHIVERY_RANDOM_STATE", "42"))
            recall_target = float(os.getenv("DELHIVERY_RECALL_TARGET", "0.80"))
            select_k = int(os.getenv("DELHIVERY_SELECT_K", "7"))
            n_clusters = int(os.getenv("DELHIVERY_N_CLUSTERS", "3"))
            api_port = int(os.getenv("DELHIVERY_API_PORT", "8000"))
        except ValueError as exc:
            raise ConfigurationError(f"Invalid numeric environment configuration: {exc}") from exc

        if not 0.0 < recall_target <= 1.0:
            raise ConfigurationError("DELHIVERY_RECALL_TARGET must be in (0.0, 1.0].")
        if select_k <= 0:
            raise ConfigurationError("DELHIVERY_SELECT_K must be positive.")
        if n_clusters < 2:
            raise ConfigurationError("DELHIVERY_N_CLUSTERS must be >= 2.")

        paths = PathConfig(
            base_dir=resolved_base,
            data_dir=_resolve_dir(resolved_base, "DELHIVERY_DATA_DIR", "data"),
            models_dir=_resolve_dir(resolved_base, "DELHIVERY_MODELS_DIR", "models"),
            outputs_dir=_resolve_dir(resolved_base, "DELHIVERY_OUTPUTS_DIR", "outputs"),
        )
        model_cfg = ModelConfig(
            random_state=random_state,
            recall_target=recall_target,
            select_k=select_k,
            n_clusters=n_clusters,
        )
        api_cfg = APIConfig(
            host=os.getenv("DELHIVERY_API_HOST", "127.0.0.1"),
            port=api_port,
        )
        return cls(
            environment=os.getenv("DELHIVERY_ENV", "development"),
            log_level=os.getenv("DELHIVERY_LOG_LEVEL", "INFO"),
            log_format=os.getenv("DELHIVERY_LOG_FORMAT", "text"),
            paths=paths,
            model=model_cfg,
            api=api_cfg,
        )

    @classmethod
    def get_instance(cls, *, reload: bool = False) -> AppSettings:
        """Return the thread-safe Singleton ``AppSettings`` instance."""
        with cls._lock:
            if cls._instance is None or reload:
                cls._instance = cls.from_env()
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the cached Singleton instance (primarily for isolated tests)."""
        with cls._lock:
            cls._instance = None
