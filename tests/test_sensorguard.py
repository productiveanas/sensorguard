"""Comprehensive SensorGuard unit, API, statistical & 172,800-row pipeline tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from sensorguard.api import app
from sensorguard.benchmark_data import generate_iot_dataset
from sensorguard.contracts import validate_and_quarantine
from sensorguard.geohash import encode_geohash
from sensorguard.reliability import analyze_sensor_reliability
from sensorguard.spatial import cluster_geohash5_duckdb
from sensorguard.statistics import cochran_contingency_test, two_way_anova


def _make_sample_records(n: int = 35, sensor_id: str = "S-01", lat: float = 6.5244, lon: float = 3.3958) -> list[dict]:
    ts = pd.date_range("2026-11-01 00:00:00", periods=n, freq="15min")
    return [
        {
            "sensor_id": sensor_id,
            "recorded_at": t.isoformat(),
            "lat": lat,
            "lon": lon,
            "temp_c": round(28.0 + 0.1 * (i % 5), 2),
            "humidity_pct": 65.0,
            "pm25_ug_m3": round(30.0 + (i % 7), 2),
            "symptom_index": round(20.0 + (i % 6), 2),
            "region": "East-Valley",
        }
        for i, t in enumerate(ts)
    ]


def test_pandera_contract_quarantines_corrupt_rows() -> None:
    rows = _make_sample_records(10)
    rows.append({**rows[0], "sensor_id": "BAD-LAT", "lat": 120.0})
    rows.append({**rows[0], "sensor_id": "BAD-TEMP", "temp_c": -999.0})
    rows.append({**rows[0], "sensor_id": "BAD-NAN", "pm25_ug_m3": float("nan")})
    df = pd.DataFrame(rows)

    res = validate_and_quarantine(df)
    assert res.total_rows == 13
    assert res.valid_rows == 10
    assert res.quarantined_rows == 3
    assert set(res.quarantined_df["sensor_id"].tolist()) == {"BAD-LAT", "BAD-TEMP", "BAD-NAN"}
    assert len(res.failure_summary) >= 3


def test_freeze_detector_exact_boundary_30_vs_29() -> None:
    ts_30 = pd.date_range("2026-11-01", periods=40, freq="15min")
    df_30 = pd.DataFrame(
        {
            "sensor_id": ["FROZEN-30"] * 40,
            "recorded_at": ts_30,
            "lat": [6.52] * 40,
            "lon": [3.39] * 40,
            "temp_c": [28.0] * 30 + [28.1 + i * 0.1 for i in range(10)],
            "humidity_pct": [60.0] * 40,
            "pm25_ug_m3": [30.0 + i * 0.5 for i in range(40)],
            "symptom_index": [20.0 + i * 0.3 for i in range(40)],
            "region": ["North-Hub"] * 40,
        }
    )
    rep_30 = analyze_sensor_reliability(df_30, freeze_threshold=30)
    assert rep_30.frozen_sensor_ids == ["FROZEN-30"]
    assert rep_30.diagnostics[0].max_consecutive_identical == 30

    df_29 = df_30.copy()
    df_29["sensor_id"] = "OK-29"
    df_29.loc[29, "temp_c"] = 29.4  # Break streak at 29 consecutive identical readings
    rep_29 = analyze_sensor_reliability(df_29, freeze_threshold=30)
    assert rep_29.frozen_sensor_ids == []
    assert rep_29.diagnostics[0].max_consecutive_identical == 29


def test_duckdb_geohash5_isolates_multisensor_hotspot_and_ignores_single_probe() -> None:
    ts = pd.date_range("2026-11-01", periods=40, freq="15min")
    frames = []
    # 3 healthy co-located sensors inside same Geohash-5 cell reporting elevated symptoms
    for idx in range(3):
        frames.append(
            pd.DataFrame(
                {
                    "sensor_id": f"OB-{idx}",
                    "recorded_at": ts,
                    "lat": 6.5244 + idx * 0.0005,
                    "lon": 3.3958 + idx * 0.0005,
                    "temp_c": 31.0,
                    "humidity_pct": 66.0,
                    "pm25_ug_m3": 145.0,
                    "symptom_index": 76.0,
                    "region": "East-Valley",
                }
            )
        )
    # 1 isolated probe far away with huge spike -> must NOT trigger multi-sensor outbreak hotspot
    frames.append(
        pd.DataFrame(
            {
                "sensor_id": "LONE-01",
                "recorded_at": ts,
                "lat": 6.9000,
                "lon": 3.8000,
                "temp_c": 32.0,
                "humidity_pct": 60.0,
                "pm25_ug_m3": 250.0,
                "symptom_index": 95.0,
                "region": "North-Hub",
            }
        )
    )
    df = pd.concat(frames, ignore_index=True)
    report = cluster_geohash5_duckdb(df, min_sensors=3, symptom_threshold=55.0)
    target_gh = encode_geohash(6.5244, 3.3958, precision=5)
    assert len(report.outbreak_clusters) == 1
    assert report.outbreak_clusters[0].geohash5 == target_gh
    assert report.outbreak_clusters[0].distinct_sensors == 3
    assert report.duckdb_query_ms < 1000.0


def test_cochran_1954_switching_and_two_way_anova() -> None:
    small = cochran_contingency_test([[1, 9], [8, 2]])
    assert small.cochran_rule_triggered is True
    assert small.test_used == "fishers_exact"
    assert small.p_value < 0.01

    large = cochran_contingency_test([[50, 30], [20, 60]])
    assert large.cochran_rule_triggered is False
    assert large.test_used == "pearson_chi2"
    assert large.p_value < 0.001

    rng = np.random.default_rng(7)
    rows = []
    for region, shift in (("North", 0.0), ("South", 20.0)):
        for band, bshift in (("Day", 0.0), ("Night", 5.0)):
            for val in rng.normal(30.0 + shift + bshift, 3.0, 25):
                rows.append({"region": region, "time_band": band, "symptom_index": float(val)})
    anova = two_way_anova(pd.DataFrame(rows), "symptom_index", "region", "time_band")
    by_term = {t.term: t for t in anova.terms}
    assert by_term["C(Q('region'))"].p_value is not None
    assert by_term["C(Q('region'))"].p_value < 1e-10


def test_fastapi_endpoints_and_422_validation() -> None:
    client = TestClient(app)

    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    records = _make_sample_records(32, "API-1") + _make_sample_records(32, "API-2", lat=6.5246, lon=3.3960)
    r_val = client.post("/api/v1/ingest/validate", json={"records": records})
    assert r_val.status_code == 200
    assert r_val.json()["valid_rows"] == 64

    r_rel = client.post("/api/v1/reliability/analyze", json={"records": records})
    assert r_rel.status_code == 200
    assert r_rel.json()["total_sensors"] == 2

    r_sp = client.post("/api/v1/spatial/clusters", json={"records": records, "min_sensors_cluster": 2})
    assert r_sp.status_code == 200
    assert r_sp.json()["cell_count"] >= 1

    r_st = client.post("/api/v1/stats/infer", json={"contingency_table": [[1, 9], [8, 2]]})
    assert r_st.status_code == 200
    assert r_st.json()["contingency"]["test_used"] == "fishers_exact"

    r_pipe = client.post(
        "/api/v1/pipeline/run",
        json={"records": records, "contingency_table": [[50, 30], [20, 60]]},
    )
    assert r_pipe.status_code == 200
    assert r_pipe.json()["contingency"]["test_used"] == "pearson_chi2"

    # Malformed request -> 422
    r_bad = client.post("/api/v1/ingest/validate", json={"records": []})
    assert r_bad.status_code == 422


def test_full_172800_row_pipeline_matches_ground_truth() -> None:
    df, gt = generate_iot_dataset(n_sensors=60, readings_per_sensor=2880, seed=42, corrupt_rows=50)
    assert len(df) == 172_850

    contract = validate_and_quarantine(df)
    assert contract.valid_rows == 172_800
    assert contract.quarantined_rows == 50

    rel = analyze_sensor_reliability(contract.valid_df, freeze_threshold=30)
    detected = set(rel.faulty_sensor_ids)
    expected = set(gt["faulty_sensors"])
    assert detected == expected, f"Mismatch detected={sorted(detected)} expected={sorted(expected)}"
    assert rel.false_alarm_reduction_pct > 50.0

    spatial = cluster_geohash5_duckdb(rel.clean_df, min_sensors=3, symptom_threshold=55.0, p95_threshold=70.0)
    assert spatial.duckdb_query_ms < 1000.0
    outbreak_hashes = {c.geohash5 for c in spatial.outbreak_clusters}
    assert gt["outbreak_geohash5"] in outbreak_hashes
