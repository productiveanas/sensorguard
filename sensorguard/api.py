"""FastAPI REST service exposing SensorGuard contracts, reliability, spatial & stats."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .contracts import validate_and_quarantine
from .reliability import analyze_sensor_reliability
from .spatial import cluster_geohash5_duckdb
from .statistics import cochran_contingency_test, two_way_anova

app = FastAPI(
    title="SensorGuard API",
    version="1.0.0",
    description=(
        "Streaming IoT reliability & biosurveillance analytics engine with "
        "Pandera data contracts, freeze/noise detection, DuckDB Geohash-5 spatial "
        "clustering, and Cochran (1954) / Two-Way ANOVA statistical inference."
    ),
)


class TelemetryRecord(BaseModel):
    sensor_id: str = Field(..., min_length=1, max_length=64)
    recorded_at: str
    lat: float
    lon: float
    temp_c: float
    humidity_pct: float
    pm25_ug_m3: float
    symptom_index: float
    region: str = Field(..., min_length=1, max_length=64)


class TelemetryBatchRequest(BaseModel):
    records: list[TelemetryRecord] = Field(..., min_length=1)
    freeze_threshold: int = Field(default=30, ge=2, le=500)
    min_sensors_cluster: int = Field(default=3, ge=1, le=50)
    symptom_threshold: float = Field(default=55.0, ge=0.0, le=100.0)


class StatsRequest(BaseModel):
    contingency_table: list[list[int]] | None = None
    anova_records: list[dict[str, Any]] | None = None
    value_col: str = "symptom_index"
    factor_a: str = "region"
    factor_b: str = "time_band"


class PipelineRequest(TelemetryBatchRequest):
    contingency_table: list[list[int]] | None = None


def _records_to_df(records: list[TelemetryRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.model_dump() for r in records])


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "sensorguard", "version": "1.0.0"}


@app.post("/api/v1/ingest/validate")
def ingest_validate(payload: TelemetryBatchRequest) -> dict[str, Any]:
    df = _records_to_df(payload.records)
    result = validate_and_quarantine(df)
    return result.to_summary_dict()


@app.post("/api/v1/reliability/analyze")
def reliability_analyze(payload: TelemetryBatchRequest) -> dict[str, Any]:
    df = _records_to_df(payload.records)
    contract = validate_and_quarantine(df)
    report = analyze_sensor_reliability(
        contract.valid_df,
        freeze_threshold=payload.freeze_threshold,
    )
    out = report.to_summary_dict()
    out["quarantined_rows"] = contract.quarantined_rows
    out["diagnostics"] = [d.to_dict() for d in report.diagnostics]
    return out


@app.post("/api/v1/spatial/clusters")
def spatial_clusters(payload: TelemetryBatchRequest) -> dict[str, Any]:
    df = _records_to_df(payload.records)
    contract = validate_and_quarantine(df)
    rel = analyze_sensor_reliability(contract.valid_df, freeze_threshold=payload.freeze_threshold)
    spatial = cluster_geohash5_duckdb(
        rel.clean_df,
        min_sensors=payload.min_sensors_cluster,
        symptom_threshold=payload.symptom_threshold,
    )
    return spatial.to_summary_dict()


@app.post("/api/v1/stats/infer")
def stats_infer(payload: StatsRequest) -> dict[str, Any]:
    if payload.contingency_table is None and not payload.anova_records:
        raise HTTPException(status_code=400, detail="Provide contingency_table and/or anova_records.")
    response: dict[str, Any] = {}
    try:
        if payload.contingency_table is not None:
            response["contingency"] = cochran_contingency_test(payload.contingency_table).to_dict()
        if payload.anova_records:
            df = pd.DataFrame(payload.anova_records)
            response["anova"] = two_way_anova(
                df, payload.value_col, payload.factor_a, payload.factor_b
            ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return response


@app.post("/api/v1/pipeline/run")
def pipeline_run(payload: PipelineRequest) -> dict[str, Any]:
    df = _records_to_df(payload.records)
    contract = validate_and_quarantine(df)
    reliability = analyze_sensor_reliability(
        contract.valid_df,
        freeze_threshold=payload.freeze_threshold,
    )
    spatial = cluster_geohash5_duckdb(
        reliability.clean_df,
        min_sensors=payload.min_sensors_cluster,
        symptom_threshold=payload.symptom_threshold,
    )
    output: dict[str, Any] = {
        "contract": contract.to_summary_dict(),
        "reliability": reliability.to_summary_dict(),
        "spatial": spatial.to_summary_dict(),
    }
    if payload.contingency_table is not None:
        output["contingency"] = cochran_contingency_test(payload.contingency_table).to_dict()
    return output
