"""K-Means hub operational segmentation and tier-mismatch analysis (Part D)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from delhivery_delay.config.settings import ModelConfig, PathConfig
from delhivery_delay.core.exceptions import ModelTrainingError
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.models.factory import ModelFactory

logger = get_logger(__name__)


@dataclass(frozen=True)
class SegmentationArtifacts:
    """Hub performance profiles, cluster separation evidence, and segment assignments."""

    hub_profile: pd.DataFrame
    separation: pd.DataFrame
    hub_segments: pd.DataFrame
    segment_profile: pd.DataFrame
    tier_mismatch: pd.DataFrame


class HubSegmenter:
    """Clusters delivery hubs by operational performance using K-Means."""

    PROFILE_COLS: ClassVar[list[str]] = [
        "mean_delivery_hours",
        "delay_rate",
        "mean_distance_km",
        "mean_n_stops",
    ]
    IMPLIED_TIER_SEGMENT: ClassVar[dict[int, str]] = {
        1: "Standard",
        2: "Watch",
        3: "Escalate",
    }

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        repository: CSVDataRepository | None = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.repository = repository or CSVDataRepository()

    @staticmethod
    def across_over_within(scaled_matrix: np.ndarray, labels: np.ndarray) -> float:
        """Compute mean inter-cluster pairwise distance divided by mean intra-cluster distance."""
        dist_matrix = np.sqrt(((scaled_matrix[:, None, :] - scaled_matrix[None, :, :]) ** 2).sum(axis=2))
        upper = np.triu_indices(len(scaled_matrix), k=1)
        pairwise_dist = dist_matrix[upper]
        same_cluster = (labels[:, None] == labels[None, :])[upper]
        return float(pairwise_dist[~same_cluster].mean() / pairwise_dist[same_cluster].mean())

    def segment(self, modelling_table: pd.DataFrame, hubs: pd.DataFrame) -> SegmentationArtifacts:
        """Profile hubs, fit K-Means, evaluate separation for K=2..5, and label segments."""
        required_cols = {"hub_id", "shipment_id", "delivery_hours", "is_delayed", "distance_km", "n_stops"}
        if not required_cols.issubset(modelling_table.columns):
            missing = sorted(required_cols - set(modelling_table.columns))
            raise ModelTrainingError(f"Modelling table missing columns for clustering: {missing}")

        profile = (
            modelling_table.groupby("hub_id")
            .agg(
                shipments=("shipment_id", "count"),
                mean_delivery_hours=("delivery_hours", "mean"),
                delay_rate=("is_delayed", "mean"),
                mean_distance_km=("distance_km", "mean"),
                mean_n_stops=("n_stops", "mean"),
            )
            .reset_index()
            .sort_values("hub_id")
            .reset_index(drop=True)
        )

        scaled = StandardScaler().fit_transform(profile[self.PROFILE_COLS])
        cfg = self.model_config
        km = ModelFactory.create_clusterer(
            n_clusters=cfg.n_clusters,
            random_state=cfg.random_state,
            n_init=cfg.kmeans_n_init,
        ).fit(scaled)

        sep_rows = []
        for k in (2, 3, 4, 5):
            labels = ModelFactory.create_clusterer(
                n_clusters=k, random_state=cfg.random_state, n_init=cfg.kmeans_n_init
            ).fit(scaled).labels_
            sizes = sorted(np.bincount(labels), reverse=True)
            sep_rows.append(
                {
                    "K": k,
                    "across_over_within": self.across_over_within(scaled, labels),
                    "cluster_sizes": "-".join(str(int(s)) for s in sizes),
                }
            )
        separation_df = pd.DataFrame(sep_rows).round(4)

        profile["cluster"] = km.labels_
        order = profile.groupby("cluster")["delay_rate"].mean().sort_values().index.tolist()
        segment_names = ["Standard", "Watch", "Escalate"]
        if len(order) != len(segment_names):
            segment_names = [f"Segment_{idx + 1}" for idx in range(len(order))]
        cluster_map = dict(zip(order, segment_names))
        profile["segment"] = profile["cluster"].map(cluster_map)

        hub_segments = profile[["hub_id", "segment"]].merge(
            hubs[["hub_id", "hub_city", "hub_tier"]], on="hub_id", how="left"
        )

        seg_prof = (
            profile.groupby("segment")
            .agg(
                hubs=("hub_id", "count"),
                mean_delivery_hours=("mean_delivery_hours", "mean"),
                delay_rate=("delay_rate", "mean"),
                mean_distance_km=("mean_distance_km", "mean"),
                mean_n_stops=("mean_n_stops", "mean"),
            )
            .reset_index()
        )
        if set(segment_names) == {"Standard", "Watch", "Escalate"}:
            seg_prof["segment"] = pd.Categorical(
                seg_prof["segment"], ["Standard", "Watch", "Escalate"]
            )
            seg_prof = seg_prof.sort_values("segment")

        tier_mismatch = hub_segments[
            hub_segments["segment"] != hub_segments["hub_tier"].map(self.IMPLIED_TIER_SEGMENT)
        ].reset_index(drop=True)

        logger.info(
            "Completed hub segmentation",
            extra={"extra_fields": {"hubs": len(profile), "mismatches": len(tier_mismatch)}},
        )
        return SegmentationArtifacts(
            hub_profile=profile.drop(columns=["cluster", "segment"]).round(4),
            separation=separation_df,
            hub_segments=hub_segments,
            segment_profile=seg_prof.round(4),
            tier_mismatch=tier_mismatch,
        )

    def save_artifacts(
        self, artifacts: SegmentationArtifacts, paths: PathConfig
    ) -> dict[str, Path]:
        """Persist hub profiling and segmentation CSV outputs."""
        paths.ensure_directories()
        return {
            "hub_profile": self.repository.write(
                artifacts.hub_profile, paths.outputs_dir / "hub_profile.csv"
            ),
            "separation": self.repository.write(
                artifacts.separation, paths.outputs_dir / "part_d_separation.csv"
            ),
            "hub_segments": self.repository.write(
                artifacts.hub_segments, paths.outputs_dir / "hub_segments.csv"
            ),
            "segment_profile": self.repository.write(
                artifacts.segment_profile, paths.outputs_dir / "segment_profile.csv"
            ),
            "tier_mismatch": self.repository.write(
                artifacts.tier_mismatch, paths.outputs_dir / "tier_vs_segment_mismatch.csv"
            ),
        }
