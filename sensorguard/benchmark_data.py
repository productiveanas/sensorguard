"""Reproducible 172,800-row synthetic IoT telemetry generator with ground truth."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .geohash import encode_geohash

REGIONS: dict[str, tuple[float, float]] = {
    "North-Hub": (6.6018, 3.3515),
    "South-Port": (6.4310, 3.4219),
    "East-Valley": (6.5244, 3.3958),
    "West-Ridge": (6.5500, 3.2700),
}


def generate_iot_dataset(
    n_sensors: int = 60,
    readings_per_sensor: int = 2880,
    seed: int = 42,
    corrupt_rows: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate 172,800 realistic 15-minute IoT biosurveillance rows (30 days x 60 probes).

    Ground truth embedded:
      - 5 frozen hardware probes stuck at elevated values for N >= 48 consecutive steps
      - 4 noisy/drifting probes emitting frequent isolated false alarm spikes
      - 1 genuine multi-sensor outbreak cluster: 4 healthy sensors co-located inside a
        single Geohash-5 cell experiencing a coordinated 4-day elevation window
    """
    rng = np.random.default_rng(seed)
    region_names = list(REGIONS.keys())
    timestamps = pd.date_range("2026-11-01 00:00:00", periods=readings_per_sensor, freq="15min")

    # Reserve sensors 0..4 (frozen), 5..8 (noisy), 9..12 (co-located healthy outbreak cluster)
    frozen_ids = [f"SG-{i:03d}" for i in range(5)]
    noisy_ids = [f"SG-{i:03d}" for i in range(5, 9)]
    outbreak_ids = [f"SG-{i:03d}" for i in range(9, 13)]
    outbreak_region = "East-Valley"
    ob_lat, ob_lon = REGIONS[outbreak_region]
    outbreak_geohash = encode_geohash(ob_lat, ob_lon, precision=5)

    frames: list[pd.DataFrame] = []
    # Smooth diurnal cycle (24h = 96 steps) shared by all healthy probes
    t_idx = np.arange(readings_per_sensor, dtype=np.float64)
    diurnal = np.sin(2.0 * np.pi * t_idx / 96.0)

    for i in range(n_sensors):
        sid = f"SG-{i:03d}"
        if sid in outbreak_ids:
            region = outbreak_region
            base_lat, base_lon = ob_lat, ob_lon
            # Tight offset (~0.3 km) guarantees all 4 probes land in the exact same Geohash-5 cell
            lat = base_lat + float(rng.uniform(-0.002, 0.002))
            lon = base_lon + float(rng.uniform(-0.002, 0.002))
        else:
            region = region_names[i % len(region_names)]
            base_lat, base_lon = REGIONS[region]
            # Spread non-outbreak probes ~15-35 km apart into distinct Geohash-5 cells
            ring = (i // len(region_names)) + 1
            angle = i * 1.15
            lat = base_lat + 0.055 * ring * np.cos(angle)
            lon = base_lon + 0.055 * ring * np.sin(angle)

        temp = 27.5 + 3.2 * diurnal + rng.normal(0.0, 0.65, readings_per_sensor)
        humidity = np.clip(68.0 - 8.0 * diurnal + rng.normal(0.0, 2.5, readings_per_sensor), 20.0, 98.0)
        pm25 = np.clip(34.0 + 7.5 * diurnal + rng.normal(0.0, 4.0, readings_per_sensor), 5.0, 95.0)
        symptom = np.clip(22.0 + 4.0 * diurnal + rng.normal(0.0, 3.2, readings_per_sensor), 2.0, 52.0)

        if sid in frozen_ids:
            # Freeze sensor stuck high on pm25 & symptom_index for 240+ intervals (2.5 days)
            start = 600 + i * 180
            end = start + 240
            pm25[start:end] = 162.5 + i
            symptom[start:end] = 79.0 + i
            temp[start:end] = 36.2

        if sid in noisy_ids:
            # Inject erratic high-frequency false alarm spikes across ~14% of intervals
            spike_idx = rng.choice(readings_per_sensor, size=int(readings_per_sensor * 0.14), replace=False)
            pm25[spike_idx] = rng.uniform(145.0, 290.0, size=spike_idx.size)
            symptom[spike_idx] = rng.uniform(72.0, 96.0, size=spike_idx.size)
            # Also add mild sensor calibration bias/jitter
            symptom = np.clip(symptom + rng.normal(4.0, 6.0, readings_per_sensor), 0.0, 100.0)

        if sid in outbreak_ids:
            # Genuine 4-day multi-sensor respiratory outbreak window (384 steps = 13.3% of month)
            ob_start, ob_end = 1500, 1884
            symptom[ob_start:ob_end] = np.clip(
                74.0 + 5.0 * np.sin(np.linspace(0, np.pi, ob_end - ob_start)) + rng.normal(0.0, 3.0, ob_end - ob_start),
                66.0,
                96.0,
            )
            pm25[ob_start:ob_end] = np.clip(
                138.0 + rng.normal(0.0, 8.0, ob_end - ob_start),
                122.0,
                195.0,
            )

        frames.append(
            pd.DataFrame(
                {
                    "sensor_id": sid,
                    "recorded_at": timestamps,
                    "lat": np.full(readings_per_sensor, round(lat, 6)),
                    "lon": np.full(readings_per_sensor, round(lon, 6)),
                    "temp_c": np.round(np.clip(temp, -10.0, 60.0), 3),
                    "humidity_pct": np.round(humidity, 2),
                    "pm25_ug_m3": np.round(pm25, 2),
                    "symptom_index": np.round(symptom, 2),
                    "region": region,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)

    # Optional bad telemetry rows to exercise Pandera quarantine pipeline
    if corrupt_rows > 0:
        bad_rows = []
        for j in range(corrupt_rows):
            kind = j % 4
            row = {
                "sensor_id": f"BAD-{j:03d}",
                "recorded_at": "2026-11-15 12:00:00",
                "lat": 6.52,
                "lon": 3.39,
                "temp_c": 28.0,
                "humidity_pct": 65.0,
                "pm25_ug_m3": 35.0,
                "symptom_index": 20.0,
                "region": "East-Valley",
            }
            if kind == 0:
                row["lat"] = 124.5  # Impossible GPS latitude
            elif kind == 1:
                row["temp_c"] = -999.0  # Hardware short-circuit sentinel
            elif kind == 2:
                row["pm25_ug_m3"] = float("nan")  # Missing reading
            else:
                row["humidity_pct"] = 148.0  # Out of range %
            bad_rows.append(row)
        df = pd.concat([df, pd.DataFrame(bad_rows)], ignore_index=True)

    ground_truth = {
        "n_sensors": n_sensors,
        "readings_per_sensor": readings_per_sensor,
        "expected_valid_rows": n_sensors * readings_per_sensor,
        "expected_corrupt_rows": corrupt_rows,
        "frozen_sensors": frozen_ids,
        "noisy_sensors": noisy_ids,
        "faulty_sensors": sorted(frozen_ids + noisy_ids),
        "outbreak_sensors": outbreak_ids,
        "outbreak_region": outbreak_region,
        "outbreak_geohash5": outbreak_geohash,
    }
    return df, ground_truth
