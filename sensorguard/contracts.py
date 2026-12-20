"""Pandera data contracts that quarantine bad IoT rows without silent drops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

REQUIRED_COLUMNS = [
    "sensor_id",
    "recorded_at",
    "lat",
    "lon",
    "temp_c",
    "humidity_pct",
    "pm25_ug_m3",
    "symptom_index",
    "region",
]

TELEMETRY_SCHEMA = pa.DataFrameSchema(
    {
        "sensor_id": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1, max_value=64),
            nullable=False,
        ),
        "recorded_at": pa.Column(
            "datetime64[ns]",
            nullable=False,
            coerce=True,
        ),
        "lat": pa.Column(
            float,
            checks=pa.Check.in_range(-90.0, 90.0),
            nullable=False,
            coerce=True,
        ),
        "lon": pa.Column(
            float,
            checks=pa.Check.in_range(-180.0, 180.0),
            nullable=False,
            coerce=True,
        ),
        "temp_c": pa.Column(
            float,
            checks=pa.Check.in_range(-40.0, 85.0),
            nullable=False,
            coerce=True,
        ),
        "humidity_pct": pa.Column(
            float,
            checks=pa.Check.in_range(0.0, 100.0),
            nullable=False,
            coerce=True,
        ),
        "pm25_ug_m3": pa.Column(
            float,
            checks=pa.Check.in_range(0.0, 1000.0),
            nullable=False,
            coerce=True,
        ),
        "symptom_index": pa.Column(
            float,
            checks=pa.Check.in_range(0.0, 100.0),
            nullable=False,
            coerce=True,
        ),
        "region": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1, max_value=64),
            nullable=False,
        ),
    },
    strict=False,
    coerce=False,
)


@dataclass
class ContractResult:
    """Result of running Pandera telemetry contract validation."""

    valid_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    total_rows: int
    valid_rows: int
    quarantined_rows: int
    failure_summary: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "quarantined_rows": self.quarantined_rows,
            "failure_summary": self.failure_summary,
        }


def validate_and_quarantine(df: pd.DataFrame) -> ContractResult:
    """Validate IoT telemetry against TELEMETRY_SCHEMA using lazy checks.

    Bad rows are never silently dropped: they are separated into quarantined_df
    along with aggregated rule failure counts for auditability.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required telemetry columns: {missing}")

    working = df.copy()
    working = working.reset_index(drop=True)

    # Pre-coerce timestamps and numerics safely so unparseable values become NaT/NaN
    # and get cleanly quarantined per row rather than crashing the whole batch.
    working["recorded_at"] = pd.to_datetime(working["recorded_at"], errors="coerce", utc=True).dt.tz_localize(None)
    for col in ("lat", "lon", "temp_c", "humidity_pct", "pm25_ug_m3", "symptom_index"):
        working[col] = pd.to_numeric(working[col], errors="coerce")

    try:
        validated = TELEMETRY_SCHEMA.validate(working, lazy=True)
        return ContractResult(
            valid_df=validated,
            quarantined_df=working.iloc[0:0].copy(),
            total_rows=len(working),
            valid_rows=len(validated),
            quarantined_rows=0,
            failure_summary={},
        )
    except SchemaErrors as exc:
        fc = exc.failure_cases
        bad_indices: set[int] = set()
        summary: dict[str, int] = {}

        if "index" in fc.columns:
            for idx in fc["index"].dropna().tolist():
                try:
                    bad_indices.add(int(idx))
                except (TypeError, ValueError):
                    pass

        for _, row in fc.iterrows():
            col_name = str(row.get("column", "schema"))
            check_name = str(row.get("check", "invalid"))
            key = f"{col_name}:{check_name}"
            summary[key] = summary.get(key, 0) + 1

        if bad_indices:
            bad_mask = working.index.isin(bad_indices)
            quarantined_df = working.loc[bad_mask].copy().reset_index(drop=True)
            valid_df = working.loc[~bad_mask].copy().reset_index(drop=True)
        else:
            # Schema-level failure affecting whole batch
            quarantined_df = working.copy()
            valid_df = working.iloc[0:0].copy()

        return ContractResult(
            valid_df=valid_df,
            quarantined_df=quarantined_df,
            total_rows=len(working),
            valid_rows=len(valid_df),
            quarantined_rows=len(quarantined_df),
            failure_summary=summary,
        )
