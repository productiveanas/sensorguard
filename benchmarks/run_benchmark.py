"""End-to-end 172,800-row benchmark for SensorGuard."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from sensorguard.benchmark_data import generate_iot_dataset
from sensorguard.contracts import validate_and_quarantine
from sensorguard.reliability import analyze_sensor_reliability
from sensorguard.spatial import cluster_geohash5_duckdb
from sensorguard.statistics import cochran_contingency_test, two_way_anova


def main() -> None:
    t_gen0 = time.perf_counter()
    df, gt = generate_iot_dataset(n_sensors=60, readings_per_sensor=2880, seed=42, corrupt_rows=50)
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0

    t_val0 = time.perf_counter()
    contract = validate_and_quarantine(df)
    val_ms = (time.perf_counter() - t_val0) * 1000.0

    t_rel0 = time.perf_counter()
    rel = analyze_sensor_reliability(contract.valid_df, freeze_threshold=30)
    rel_ms = (time.perf_counter() - t_rel0) * 1000.0

    spatial = cluster_geohash5_duckdb(rel.clean_df, min_sensors=3, symptom_threshold=55.0, p95_threshold=70.0)

    # Contingency table: Faulty vs Healthy sensors x Alarm Triggered vs Normal
    faulty_set = set(rel.faulty_sensor_ids)
    is_faulty = contract.valid_df["sensor_id"].isin(faulty_set)
    is_alarm = (contract.valid_df["symptom_index"] >= 65.0) | (contract.valid_df["pm25_ug_m3"] >= 120.0)
    ct = [
        [int((is_faulty & is_alarm).sum()), int((is_faulty & ~is_alarm).sum())],
        [int((~is_faulty & is_alarm).sum()), int((~is_faulty & ~is_alarm).sum())],
    ]
    contingency = cochran_contingency_test(ct)
    cochran_small = cochran_contingency_test([[1, 9], [8, 2]])

    # Two-Way ANOVA on clean telemetry (region x day/night band)
    anova_df = rel.clean_df[["region", "recorded_at", "symptom_index"]].copy()
    hours = pd.to_datetime(anova_df["recorded_at"]).dt.hour
    anova_df["time_band"] = hours.map(lambda h: "Day" if 6 <= h < 18 else "Night")
    anova = two_way_anova(anova_df, "symptom_index", "region", "time_band")

    detected = set(rel.faulty_sensor_ids)
    expected = set(gt["faulty_sensors"])
    tp = len(detected & expected)
    fp = len(detected - expected)
    fn = len(expected - detected)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    outbreak_detected = gt["outbreak_geohash5"] in {c.geohash5 for c in spatial.outbreak_clusters}

    results = {
        "dataset": {
            "total_input_rows": len(df),
            "valid_rows": contract.valid_rows,
            "quarantined_rows": contract.quarantined_rows,
            "n_sensors": gt["n_sensors"],
            "readings_per_sensor": gt["readings_per_sensor"],
            "generation_ms": round(gen_ms, 2),
        },
        "timings_ms": {
            "pandera_validation_ms": round(val_ms, 2),
            "reliability_analysis_ms": round(rel_ms, 2),
            "geohash_encode_ms": round(spatial.geohash_encode_ms, 2),
            "duckdb_spatial_query_ms": round(spatial.duckdb_query_ms, 2),
            "total_pipeline_ms": round(val_ms + rel_ms + spatial.geohash_encode_ms + spatial.duckdb_query_ms, 2),
        },
        "reliability": {
            "expected_faulty_sensors": len(expected),
            "detected_faulty_sensors": len(detected),
            "frozen_sensors": len(rel.frozen_sensor_ids),
            "noisy_sensors": len(rel.noisy_sensor_ids),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "naive_alarms": rel.naive_alarms,
            "faulty_sensor_alarms": rel.faulty_sensor_alarms,
            "faulty_sensor_alarm_share_pct": round(rel.faulty_sensor_alarm_share_pct, 2),
            "verified_alarms": rel.verified_alarms,
            "false_alarm_reduction_pct": round(rel.false_alarm_reduction_pct, 2),
        },
        "spatial": {
            "geohash_cells": spatial.cell_count,
            "outbreak_geohash5": gt["outbreak_geohash5"],
            "outbreak_detected": outbreak_detected,
            "outbreak_clusters": [c.to_dict() for c in spatial.outbreak_clusters],
        },
        "statistics": {
            "faulty_vs_alarm_table": ct,
            "faulty_vs_alarm_test": contingency.to_dict(),
            "small_sample_cochran_check": cochran_small.to_dict(),
            "two_way_anova": anova.to_dict(),
        },
    }

    out_path = ROOT / "benchmarks" / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"SENSORGUARD_BENCHMARK rows={contract.valid_rows} quarantined={contract.quarantined_rows} "
        f"faulty={len(detected)}/{len(expected)} precision={precision:.2f} recall={recall:.2f} "
        f"naive_alarms={rel.naive_alarms} faulty_share_pct={rel.faulty_sensor_alarm_share_pct:.2f} "
        f"verified_alarms={rel.verified_alarms} reduction_pct={rel.false_alarm_reduction_pct:.2f} "
        f"duckdb_ms={spatial.duckdb_query_ms:.2f} pandera_ms={val_ms:.2f} rel_ms={rel_ms:.2f} "
        f"outbreak_detected={outbreak_detected}"
    )


if __name__ == "__main__":
    main()
