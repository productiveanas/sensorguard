"""DuckDB columnar spatial clustering over Geohash-5 (~4.9 km) cells."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .geohash import encode_geohash_series


@dataclass
class GeohashCluster:
    geohash5: str
    region: str
    reading_count: int
    distinct_sensors: int
    center_lat: float
    center_lon: float
    median_temp_c: float
    median_pm25: float
    median_symptom_index: float
    p95_symptom_index: float
    robust_z_score: float
    is_outbreak_hotspot: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "geohash5": self.geohash5,
            "region": self.region,
            "reading_count": self.reading_count,
            "distinct_sensors": self.distinct_sensors,
            "center_lat": round(self.center_lat, 5),
            "center_lon": round(self.center_lon, 5),
            "median_temp_c": round(self.median_temp_c, 2),
            "median_pm25": round(self.median_pm25, 2),
            "median_symptom_index": round(self.median_symptom_index, 2),
            "p95_symptom_index": round(self.p95_symptom_index, 2),
            "robust_z_score": round(self.robust_z_score, 2),
            "is_outbreak_hotspot": self.is_outbreak_hotspot,
        }


@dataclass
class SpatialClusterReport:
    total_rows_queried: int
    cell_count: int
    outbreak_clusters: list[GeohashCluster]
    all_clusters: list[GeohashCluster]
    duckdb_query_ms: float
    geohash_encode_ms: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_rows_queried": self.total_rows_queried,
            "cell_count": self.cell_count,
            "outbreak_cluster_count": len(self.outbreak_clusters),
            "outbreak_clusters": [c.to_dict() for c in self.outbreak_clusters],
            "duckdb_query_ms": round(self.duckdb_query_ms, 2),
            "geohash_encode_ms": round(self.geohash_encode_ms, 2),
        }


def cluster_geohash5_duckdb(
    df: pd.DataFrame,
    min_sensors: int = 3,
    symptom_threshold: float = 55.0,
    p95_threshold: float = 70.0,
) -> SpatialClusterReport:
    """Aggregate clean telemetry into Geohash-5 cells with DuckDB columnar SQL.

    Flags a hotspot only when at least `min_sensors` distinct healthy probes in
    the same ~5 km cell corroborate elevated symptom medians or p95 tails.
    """
    if df.empty:
        return SpatialClusterReport(0, 0, [], [], 0.0, 0.0)

    work = df
    t_gh0 = time.perf_counter()
    if "geohash5" not in work.columns:
        work = df.copy()
        work["geohash5"] = encode_geohash_series(work["lat"].to_numpy(), work["lon"].to_numpy(), precision=5)
    geohash_ms = (time.perf_counter() - t_gh0) * 1000.0

    con = duckdb.connect(":memory:")
    try:
        con.register("telemetry", work)
        t_q0 = time.perf_counter()
        agg = con.execute(
            """
            SELECT
                geohash5,
                region,
                COUNT(*)::BIGINT AS reading_count,
                COUNT(DISTINCT sensor_id)::BIGINT AS distinct_sensors,
                AVG(lat) AS center_lat,
                AVG(lon) AS center_lon,
                MEDIAN(temp_c) AS median_temp_c,
                MEDIAN(pm25_ug_m3) AS median_pm25,
                MEDIAN(symptom_index) AS median_symptom_index,
                QUANTILE_CONT(symptom_index, 0.95) AS p95_symptom_index
            FROM telemetry
            GROUP BY geohash5, region
            ORDER BY p95_symptom_index DESC, median_symptom_index DESC
            """
        ).fetchdf()
        query_ms = (time.perf_counter() - t_q0) * 1000.0
    finally:
        con.close()

    if agg.empty:
        return SpatialClusterReport(len(work), 0, [], [], query_ms, geohash_ms)

    p95_vals = agg["p95_symptom_index"].to_numpy(dtype=np.float64)
    g_med = float(np.median(p95_vals))
    g_mad = float(np.median(np.abs(p95_vals - g_med)))
    denom = max(1.4826 * g_mad, 1.0)

    clusters: list[GeohashCluster] = []
    outbreaks: list[GeohashCluster] = []
    for _, row in agg.iterrows():
        p95 = float(row["p95_symptom_index"])
        med_sym = float(row["median_symptom_index"])
        n_sensors = int(row["distinct_sensors"])
        rz = (p95 - g_med) / denom
        # Outbreak requires multi-sensor corroboration + sustained median OR sharp p95 spike
        is_hotspot = (
            n_sensors >= min_sensors
            and (med_sym >= symptom_threshold or p95 >= p95_threshold)
        )
        cluster = GeohashCluster(
            geohash5=str(row["geohash5"]),
            region=str(row["region"]),
            reading_count=int(row["reading_count"]),
            distinct_sensors=n_sensors,
            center_lat=float(row["center_lat"]),
            center_lon=float(row["center_lon"]),
            median_temp_c=float(row["median_temp_c"]),
            median_pm25=float(row["median_pm25"]),
            median_symptom_index=med_sym,
            p95_symptom_index=p95,
            robust_z_score=rz,
            is_outbreak_hotspot=is_hotspot,
        )
        clusters.append(cluster)
        if is_hotspot:
            outbreaks.append(cluster)

    return SpatialClusterReport(
        total_rows_queried=len(work),
        cell_count=len(clusters),
        outbreak_clusters=outbreaks,
        all_clusters=clusters,
        duckdb_query_ms=query_ms,
        geohash_encode_ms=geohash_ms,
    )
