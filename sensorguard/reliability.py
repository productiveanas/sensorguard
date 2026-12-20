"""Sensor reliability engine: freeze detection (N>=30), median/MAD drift, noise isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .geohash import encode_geohash_series

MONITORED_CHANNELS = ("temp_c", "pm25_ug_m3", "symptom_index")


@dataclass
class SensorDiagnostic:
    sensor_id: str
    region: str
    reading_count: int
    max_consecutive_identical: int
    frozen_channel: str | None
    frozen: bool
    noisy_or_drifted: bool
    faulty: bool
    reasons: list[str]
    sensor_median_symptom: float
    regional_median_symptom: float
    spike_rate_pct: float
    naive_alarm_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "region": self.region,
            "reading_count": self.reading_count,
            "max_consecutive_identical": self.max_consecutive_identical,
            "frozen_channel": self.frozen_channel,
            "frozen": self.frozen,
            "noisy_or_drifted": self.noisy_or_drifted,
            "faulty": self.faulty,
            "reasons": self.reasons,
            "sensor_median_symptom": round(self.sensor_median_symptom, 2),
            "regional_median_symptom": round(self.regional_median_symptom, 2),
            "spike_rate_pct": round(self.spike_rate_pct, 2),
            "naive_alarm_count": self.naive_alarm_count,
        }


@dataclass
class ReliabilityReport:
    total_rows: int
    total_sensors: int
    faulty_sensor_ids: list[str]
    frozen_sensor_ids: list[str]
    noisy_sensor_ids: list[str]
    diagnostics: list[SensorDiagnostic]
    naive_alarms: int
    faulty_sensor_alarms: int
    faulty_sensor_alarm_share_pct: float
    verified_alarms: int
    false_alarm_reduction_pct: float
    clean_df: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "total_sensors": self.total_sensors,
            "faulty_sensor_count": len(self.faulty_sensor_ids),
            "faulty_sensor_ids": self.faulty_sensor_ids,
            "frozen_sensor_ids": self.frozen_sensor_ids,
            "noisy_sensor_ids": self.noisy_sensor_ids,
            "naive_alarms": self.naive_alarms,
            "faulty_sensor_alarms": self.faulty_sensor_alarms,
            "faulty_sensor_alarm_share_pct": round(self.faulty_sensor_alarm_share_pct, 2),
            "verified_alarms": self.verified_alarms,
            "false_alarm_reduction_pct": round(self.false_alarm_reduction_pct, 2),
        }


def _max_run_length(values: np.ndarray) -> int:
    """Vectorized max consecutive identical non-NaN reading length."""
    n = values.size
    if n == 0:
        return 0
    if n == 1:
        return 1
    changes = values[1:] != values[:-1]
    # Treat NaN pairs as breaks so missing data never looks like a frozen hardware value
    if np.issubdtype(values.dtype, np.floating):
        nan_mask = np.isnan(values)
        changes = changes | nan_mask[1:] | nan_mask[:-1]
    change_idx = np.flatnonzero(changes) + 1
    boundaries = np.empty(change_idx.size + 2, dtype=np.int64)
    boundaries[0] = 0
    boundaries[1:-1] = change_idx
    boundaries[-1] = n
    return int(np.diff(boundaries).max())


def _mad(values: np.ndarray) -> float:
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def analyze_sensor_reliability(
    df: pd.DataFrame,
    freeze_threshold: int = 30,
    alarm_symptom_threshold: float = 65.0,
    alarm_pm25_threshold: float = 120.0,
    corroboration_min_sensors: int = 2,
) -> ReliabilityReport:
    """Isolate frozen (N>=30) and noisy/drifting IoT probes and measure alarm noise reduction.

    Uses robust median / MAD baselines against regional peers at matching timestamps
    so a real multi-sensor outbreak never gets misclassified as a faulty probe.
    """
    if df.empty:
        return ReliabilityReport(
            total_rows=0,
            total_sensors=0,
            faulty_sensor_ids=[],
            frozen_sensor_ids=[],
            noisy_sensor_ids=[],
            diagnostics=[],
            naive_alarms=0,
            faulty_sensor_alarms=0,
            faulty_sensor_alarm_share_pct=0.0,
            verified_alarms=0,
            false_alarm_reduction_pct=0.0,
            clean_df=df.copy(),
        )

    ordered = df.sort_values(["sensor_id", "recorded_at"], kind="mergesort").reset_index(drop=True)

    # Naive threshold alert mask (what a legacy unguarded dashboard fires)
    naive_mask = (ordered["symptom_index"] >= alarm_symptom_threshold) | (
        ordered["pm25_ug_m3"] >= alarm_pm25_threshold
    )
    ordered["_naive_alarm"] = naive_mask

    # Regional peer median at each timestamp for drift / isolated spike scoring
    peer_sym_med = ordered.groupby(["region", "recorded_at"], sort=False)["symptom_index"].transform("median")
    peer_pm_med = ordered.groupby(["region", "recorded_at"], sort=False)["pm25_ug_m3"].transform("median")
    raw_spike = (
        ((ordered["symptom_index"] - peer_sym_med) >= 28.0)
        | ((ordered["pm25_ug_m3"] - peer_pm_med) >= 80.0)
    )
    # Spatial corroboration: a reading is an *isolated* hardware spike only if no
    # other distinct sensor inside the same Geohash-5 (~5 km) cell spikes at the same timestamp.
    if "geohash5" not in ordered.columns and {"lat", "lon"}.issubset(ordered.columns):
        ordered["geohash5"] = encode_geohash_series(
            ordered["lat"].to_numpy(), ordered["lon"].to_numpy(), precision=5
        )
    if "geohash5" in ordered.columns and raw_spike.any():
        sp_rows = ordered.loc[raw_spike, ["geohash5", "recorded_at", "sensor_id"]]
        co_spiking = sp_rows.groupby(["geohash5", "recorded_at"], sort=False)["sensor_id"].transform("nunique")
        isolated_flag = pd.Series(False, index=ordered.index)
        isolated_flag.loc[sp_rows.index] = co_spiking < corroboration_min_sensors
        ordered["_isolated_spike"] = isolated_flag
    else:
        ordered["_isolated_spike"] = raw_spike

    # Regional overall median & MAD baselines across all readings
    reg_stats: dict[str, tuple[float, float, float, float]] = {}
    for region, grp in ordered.groupby("region", sort=False):
        s_vals = grp["symptom_index"].to_numpy(dtype=np.float64)
        p_vals = grp["pm25_ug_m3"].to_numpy(dtype=np.float64)
        reg_stats[str(region)] = (
            float(np.median(s_vals)),
            max(_mad(s_vals), 1.0),
            float(np.median(p_vals)),
            max(_mad(p_vals), 1.0),
        )

    diagnostics: list[SensorDiagnostic] = []
    faulty_ids: list[str] = []
    frozen_ids: list[str] = []
    noisy_ids: list[str] = []

    for sensor_id, grp in ordered.groupby("sensor_id", sort=False):
        sid = str(sensor_id)
        region = str(grp["region"].iloc[0])
        reg_s_med, reg_s_mad, reg_p_med, reg_p_mad = reg_stats[region]

        best_run = 0
        frozen_channel: str | None = None
        for ch in MONITORED_CHANNELS:
            run_len = _max_run_length(grp[ch].to_numpy(dtype=np.float64))
            if run_len > best_run:
                best_run = run_len
                frozen_channel = ch
        is_frozen = best_run >= freeze_threshold

        s_vals = grp["symptom_index"].to_numpy(dtype=np.float64)
        p_vals = grp["pm25_ug_m3"].to_numpy(dtype=np.float64)
        s_med = float(np.median(s_vals))
        p_med = float(np.median(p_vals))
        s_mad = _mad(s_vals)
        p_mad = _mad(p_vals)

        spike_rate_pct = float(grp["_isolated_spike"].mean() * 100.0)
        # Robust z-score of sensor median against regional peer distribution (scaled MAD * 1.4826)
        s_robust_z = abs(s_med - reg_s_med) / (1.4826 * reg_s_mad)
        p_robust_z = abs(p_med - reg_p_med) / (1.4826 * reg_p_mad)
        mad_inflation = (s_mad > 2.2 * reg_s_mad) or (p_mad > 2.2 * reg_p_mad)

        reasons: list[str] = []
        if is_frozen:
            reasons.append(f"frozen_{frozen_channel}_run_{best_run}")
        is_noisy_or_drifted = False
        if spike_rate_pct >= 5.0:
            is_noisy_or_drifted = True
            reasons.append(f"isolated_spike_rate_{spike_rate_pct:.1f}pct")
        elif mad_inflation and (s_robust_z >= 2.0 or p_robust_z >= 2.0):
            is_noisy_or_drifted = True
            reasons.append("robust_mad_drift")
        elif not is_frozen and (s_robust_z >= 4.0 or p_robust_z >= 4.0):
            is_noisy_or_drifted = True
            reasons.append("sustained_baseline_offset")

        faulty = is_frozen or is_noisy_or_drifted
        if is_frozen:
            frozen_ids.append(sid)
        if is_noisy_or_drifted:
            noisy_ids.append(sid)
        if faulty:
            faulty_ids.append(sid)

        diagnostics.append(
            SensorDiagnostic(
                sensor_id=sid,
                region=region,
                reading_count=len(grp),
                max_consecutive_identical=best_run,
                frozen_channel=frozen_channel if is_frozen else None,
                frozen=is_frozen,
                noisy_or_drifted=is_noisy_or_drifted,
                faulty=faulty,
                reasons=reasons,
                sensor_median_symptom=s_med,
                regional_median_symptom=reg_s_med,
                spike_rate_pct=spike_rate_pct,
                naive_alarm_count=int(grp["_naive_alarm"].sum()),
            )
        )

    naive_alarms = int(ordered["_naive_alarm"].sum())
    faulty_set = set(faulty_ids)
    faulty_alarm_mask = ordered["_naive_alarm"] & ordered["sensor_id"].isin(faulty_set)
    faulty_sensor_alarms = int(faulty_alarm_mask.sum())
    faulty_share_pct = (faulty_sensor_alarms / naive_alarms * 100.0) if naive_alarms > 0 else 0.0

    clean_df = ordered.loc[~ordered["sensor_id"].isin(faulty_set)].drop(
        columns=["_naive_alarm", "_isolated_spike"]
    ).reset_index(drop=True)

    # Corroborated alarm rule: after removing faulty probes, an alarm only fires when
    # at least `corroboration_min_sensors` distinct healthy probes in the same region
    # breach threshold at the same timestamp (eliminating single-probe random jitter).
    clean_alarm_mask = (clean_df["symptom_index"] >= alarm_symptom_threshold) | (
        clean_df["pm25_ug_m3"] >= alarm_pm25_threshold
    )
    if clean_alarm_mask.any():
        alarm_rows = clean_df.loc[clean_alarm_mask, ["region", "recorded_at", "sensor_id"]]
        corr_counts = alarm_rows.groupby(["region", "recorded_at"], sort=False)["sensor_id"].transform("nunique")
        verified_alarms = int((corr_counts >= corroboration_min_sensors).sum())
    else:
        verified_alarms = 0

    reduction_pct = ((naive_alarms - verified_alarms) / naive_alarms * 100.0) if naive_alarms > 0 else 0.0

    return ReliabilityReport(
        total_rows=len(ordered),
        total_sensors=len(diagnostics),
        faulty_sensor_ids=sorted(faulty_ids),
        frozen_sensor_ids=sorted(frozen_ids),
        noisy_sensor_ids=sorted(noisy_ids),
        diagnostics=diagnostics,
        naive_alarms=naive_alarms,
        faulty_sensor_alarms=faulty_sensor_alarms,
        faulty_sensor_alarm_share_pct=faulty_share_pct,
        verified_alarms=verified_alarms,
        false_alarm_reduction_pct=reduction_pct,
        clean_df=clean_df,
    )
