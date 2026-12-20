# SensorGuard

**A streaming IoT sensor reliability and biosurveillance analytics engine that catches broken hardware before it floods dashboards with fake alarms—while isolating real, multi-sensor health outbreaks in milliseconds.**

---

## What It Does (In Plain English)

When dozens or thousands of air-quality and public-health sensors send readings every 15 minutes, two problems ruin ordinary alert dashboards:
- **Faulty hardware screams louder than real emergencies.** A single frozen sensor stuck at a high number—or one noisy probe throwing random spikes—can generate most of the alerts on a monitoring board.
- **Bad data slips in silently.** Impossible GPS coordinates (`lat = 124.5`), short-circuit values (`-999°C`), and missing numbers corrupt averages and trigger false statistics.

**SensorGuard protects the entire pipeline from raw sensor packet to statistical report:**
1. **Strict Data Contracts (`Pandera`)** quarantine impossible or missing rows without silently dropping them.
2. **Freeze & Noise Isolation (`NumPy` / `pandas`)** flags probes stuck on identical values for `N ≥ 30` consecutive readings and isolates erratic single-sensor spikes using **Geohash-5 spatial corroboration** (so real multi-sensor outbreaks are never mistaken for broken hardware).
3. **Sub-Second Spatial Clustering (`DuckDB`)** groups clean readings into **Geohash-5 (~4.9 km × 4.9 km)** cells and highlights hotspots only when multiple distinct healthy sensors agree.
4. **Adaptive Statistical Inference (`SciPy` / `statsmodels`)** automatically enforces **Cochran's (1954) rule** (switching from Pearson Chi-Square to Fisher's Exact or Monte Carlo simulation when sample cells are small) alongside **Type-II Two-Way ANOVA**.

## Why It Matters

In public health, industrial monitoring, and climate networks, **alert fatigue costs real lives and money**. If teams ignore dashboards because half the alarms come from broken probes, real outbreaks get missed. SensorGuard separates *hardware failure* from *real community risk* automatically, backed by reproducible tests and auditable math.

## Who It Helps

- **Public-Health & Biosurveillance Teams** tracking localized respiratory or air-quality clusters without chasing phantom single-probe alerts.
- **IoT & Environmental Operations Engineers** who want automated hardware health checks and clear quarantine reports for broken field sensors.
- **Data Scientists & Research Analysts** who need strict Pandera contracts and valid Cochran (1954) p-values instead of brittle spreadsheet formulas.

---

## Pipeline Architecture

```
Raw IoT Telemetry (JSON / DataFrame)
        │
        ▼
┌─────────────────────────────────┐
│ 1. Pandera Data Contract        │  Validates GPS, temp, humidity, PM2.5, symptom bounds
│    validate_and_quarantine()    │  Quarantines bad rows with rule-level audit counts
└───────────────┬─────────────────┘
                ▼
┌─────────────────────────────────┐
│ 2. Reliability Engine           │  Freeze detector (N ≥ 30 consecutive identical values)
│    analyze_sensor_reliability() │  Geohash-5 neighbor corroboration separates isolated
│                                 │  glitches from genuine multi-sensor outbreaks
└───────────────┬─────────────────┘
                ▼
┌─────────────────────────────────┐
│ 3. DuckDB Spatial Clustering    │  Columnar SQL GROUP BY geohash5 (~4.9 km cell)
│    cluster_geohash5_duckdb()    │  Robust median/MAD z-score & multi-sensor hotspot flag
└───────────────┬─────────────────┘
                ▼
┌─────────────────────────────────┐
│ 4. Inferential Statistics       │  Cochran (1954) Chi-Square ↔ Fisher's Exact / Monte Carlo
│    cochran_contingency_test()   │  Type-II Two-Way ANOVA (factor A, B, A:B interaction)
│    two_way_anova()              │
└─────────────────────────────────┘
```

---

## Verified Local Test & Benchmark Results

Run on **Python 3.13.9**, **Pandera 0.37.1**, **DuckDB 1.5.5**, **SciPy 1.16.3**, **pandas 2.3.3**, **statsmodels 0.14.5**, and **FastAPI 0.141.1** (`pytest -v tests/` → **`6 passed in 22.37s`**):

- **Benchmark Dataset (`benchmarks/run_benchmark.py`, seed `42`):**
  - `172,850` total input rows (`60` sensors × `2,880` 15-min readings = `172,800` valid rows + `50` injected corrupt rows).
  - Embedded ground truth: `5` frozen probes (`N = 240` stuck intervals), `4` noisy/drifting probes, and `1` genuine multi-sensor outbreak cluster (`4` healthy co-located probes in Geohash-5 cell **`s14mj`**, `East-Valley`).

| Metric | Measured Result |
| --- | --- |
| Pandera quarantine accuracy | **50 / 50 corrupt rows quarantined** (`172,800` valid rows kept) |
| Faulty sensor detection | **9 / 9 isolated (`precision = 1.00`, `recall = 1.00`)** — `5` frozen, `0` healthy outbreak probes misclassified |
| Naive threshold alarms | **4,348** alerts |
| Alarms from isolated faulty probes | **2,812 (`64.67%` of all naive alerts)** |
| Verified multi-sensor alarms | **1,536** alerts (**`64.67%` alert reduction**) |
| Geohash-5 outbreak cluster isolated | **`s14mj` (`East-Valley`)** — `4` distinct sensors, `p95 = 78.32`, **`robust_z = 49.34`** |
| Pandera validation time | `1,405.45 ms` |
| Reliability & corroboration time | `1,512.03 ms` |
| Geohash-5 cached encoding | `0.01 ms` (already populated from reliability step) |
| **DuckDB columnar spatial query** | **`108.65 ms`** across `48` Geohash-5 cells |
| **Total end-to-end pipeline** | **`3,026.15 ms`** for `172,850` rows |
| Full-dataset contingency test | `pearson_chi2` (`χ² = 8,631.67`, `p = 0.0`, `min_expected = 652.2`) |
| Sparse small-sample check (`[[1,9],[8,2]]`) | **`fishers_exact`** auto-triggered (`pct_below_5 = 50.0% > 20%`, `p = 0.0055`) |
| Two-Way ANOVA (`n = 146,880` clean rows) | `region`: `F = 714.06, p = 0.0` · `time_band`: `F = 19.39, p = 1.07e-5` · interaction: `F = 0.13, p = 0.943` |

*Note:* The 5 frozen probes stuck at elevated values also cross the isolated-spike threshold, so `noisy_sensors` counts `9` while total unique `faulty_sensor_ids` is strictly `9/9`. Raw JSON output is saved in `benchmarks/results.json`.

Exact benchmark output line:
```text
SENSORGUARD_BENCHMARK rows=172800 quarantined=50 faulty=9/9 precision=1.00 recall=1.00 naive_alarms=4348 faulty_share_pct=64.67 verified_alarms=1536 reduction_pct=64.67 duckdb_ms=108.65 pandera_ms=1405.45 rel_ms=1512.03 outbreak_detected=True
```

*Honest note on dataset scope:* The reproducible generator in `sensorguard/benchmark_data.py` validates the exact algorithms against known ground truth. Real field noise distributions vary by hardware vendor and climate; alert thresholds (`freeze_threshold`, `symptom_threshold`, `pm25_ug_m3`) are configurable per deployment.

---

## FastAPI Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /healthz` | Liveness check |
| `POST /api/v1/ingest/validate` | Run Pandera schema validation & quarantine summary |
| `POST /api/v1/reliability/analyze` | Isolate frozen (`N ≥ 30`) and noisy/drifting probes with per-sensor diagnostics |
| `POST /api/v1/spatial/clusters` | Aggregate clean telemetry into Geohash-5 cells via DuckDB SQL |
| `POST /api/v1/stats/infer` | Run Cochran (1954) adaptive contingency tests and/or Type-II Two-Way ANOVA |
| `POST /api/v1/pipeline/run` | Execute full end-to-end pipeline in one request |

---

## Quick Start

```bash
pip install -r requirements.txt
pytest -v tests/
python benchmarks/run_benchmark.py
uvicorn sensorguard.api:app --host 0.0.0.0 --port 8000
```

Or with Docker:
```bash
docker build -t sensorguard:latest .
docker run --rm -p 8000:8000 sensorguard:latest
```
