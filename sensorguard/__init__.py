"""SensorGuard: Streaming IoT Reliability & Biosurveillance Analytics Engine."""

from .contracts import TELEMETRY_SCHEMA, ContractResult, validate_and_quarantine
from .geohash import encode_geohash, encode_geohash_series, haversine_km
from .reliability import ReliabilityReport, SensorDiagnostic, analyze_sensor_reliability
from .spatial import GeohashCluster, SpatialClusterReport, cluster_geohash5_duckdb
from .statistics import AnovaResult, ContingencyResult, cochran_contingency_test, two_way_anova

__all__ = [
    "TELEMETRY_SCHEMA",
    "ContractResult",
    "validate_and_quarantine",
    "encode_geohash",
    "encode_geohash_series",
    "haversine_km",
    "ReliabilityReport",
    "SensorDiagnostic",
    "analyze_sensor_reliability",
    "GeohashCluster",
    "SpatialClusterReport",
    "cluster_geohash5_duckdb",
    "AnovaResult",
    "ContingencyResult",
    "cochran_contingency_test",
    "two_way_anova",
]
