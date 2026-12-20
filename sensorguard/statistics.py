"""Inferential statistics: Cochran (1954) adaptive contingency tests & Two-Way ANOVA."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols


@dataclass
class ContingencyResult:
    test_used: str
    cochran_rule_triggered: bool
    cochran_reason: str
    statistic: float
    p_value: float
    min_expected: float
    pct_cells_below_5: float
    expected_frequencies: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_used": self.test_used,
            "cochran_rule_triggered": self.cochran_rule_triggered,
            "cochran_reason": self.cochran_reason,
            "statistic": round(self.statistic, 6),
            "p_value": float(self.p_value),
            "min_expected": round(self.min_expected, 4),
            "pct_cells_below_5": round(self.pct_cells_below_5, 2),
            "expected_frequencies": [[round(float(x), 4) for x in row] for row in self.expected_frequencies],
        }


@dataclass
class AnovaTerm:
    term: str
    sum_sq: float
    df: float
    f_stat: float | None
    p_value: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "sum_sq": round(self.sum_sq, 4),
            "df": round(self.df, 2),
            "f_stat": round(self.f_stat, 4) if self.f_stat is not None else None,
            "p_value": float(self.p_value) if self.p_value is not None else None,
        }


@dataclass
class AnovaResult:
    value_col: str
    factor_a: str
    factor_b: str
    n_observations: int
    terms: list[AnovaTerm]

    def to_dict(self) -> dict[str, Any]:
        return {
            "value_col": self.value_col,
            "factor_a": self.factor_a,
            "factor_b": self.factor_b,
            "n_observations": self.n_observations,
            "terms": [t.to_dict() for t in self.terms],
        }


def _monte_carlo_chi2_p_value(observed: np.ndarray, expected: np.ndarray, n_resamples: int = 2000, seed: int = 42) -> float:
    """Seeded Monte Carlo exact p-value for r x c contingency tables with sparse cells."""
    total = int(observed.sum())
    if total == 0:
        return 1.0
    obs_chi2 = float(((observed - expected) ** 2 / np.where(expected > 0, expected, 1.0)).sum())
    probs = (expected / total).ravel()
    rng = np.random.default_rng(seed)
    exp_flat = expected.ravel()
    safe_exp = np.where(exp_flat > 0, exp_flat, 1.0)
    exceed = 0
    for _ in range(n_resamples):
        sample = rng.multinomial(total, probs)
        sim_chi2 = float(((sample - exp_flat) ** 2 / safe_exp).sum())
        if sim_chi2 >= obs_chi2 - 1e-12:
            exceed += 1
    return (exceed + 1.0) / (n_resamples + 1.0)


def cochran_contingency_test(table: list[list[int]]) -> ContingencyResult:
    """Run Pearson Chi-Square, switching per Cochran (1954) when expected counts are small.

    Cochran's (1954) rule triggers when any expected cell count < 1 OR more than
    20% of expected cells are < 5:
      - 2x2 table -> Fisher's Exact test
      - larger r x c table -> SciPy MonteCarloMethod (if supported) or seeded MC simulation
    """
    arr = np.asarray(table, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("Contingency table must be a 2D matrix of at least 2x2")
    if (arr < 0).any():
        raise ValueError("Contingency table counts must be non-negative")
    if arr.sum() == 0:
        raise ValueError("Contingency table sum must be greater than zero")

    chi2_stat, chi2_p, _, expected = stats.chi2_contingency(arr, correction=False)
    min_exp = float(expected.min())
    pct_below_5 = float((expected < 5.0).mean() * 100.0)

    reasons: list[str] = []
    if min_exp < 1.0:
        reasons.append(f"min_expected={min_exp:.2f}<1")
    if pct_below_5 > 20.0:
        reasons.append(f"pct_below_5={pct_below_5:.1f}%>20%")
    triggered = len(reasons) > 0

    if not triggered:
        return ContingencyResult(
            test_used="pearson_chi2",
            cochran_rule_triggered=False,
            cochran_reason="all_expected_counts_sufficient",
            statistic=float(chi2_stat),
            p_value=float(chi2_p),
            min_expected=min_exp,
            pct_cells_below_5=pct_below_5,
            expected_frequencies=expected.tolist(),
        )

    if arr.shape == (2, 2):
        odds_ratio, fisher_p = stats.fisher_exact(arr)
        return ContingencyResult(
            test_used="fishers_exact",
            cochran_rule_triggered=True,
            cochran_reason="; ".join(reasons),
            statistic=float(odds_ratio),
            p_value=float(fisher_p),
            min_expected=min_exp,
            pct_cells_below_5=pct_below_5,
            expected_frequencies=expected.tolist(),
        )

    # r x c table (> 2x2) with small expected frequencies
    sig = inspect.signature(stats.chi2_contingency)
    if "method" in sig.parameters and hasattr(stats, "MonteCarloMethod"):
        mc_res = stats.chi2_contingency(
            arr, correction=False, method=stats.MonteCarloMethod(n_resamples=2000, rng=42)
        )
        mc_p = float(mc_res.pvalue)
    else:
        mc_p = _monte_carlo_chi2_p_value(arr, expected, n_resamples=2000, seed=42)

    return ContingencyResult(
        test_used="chi2_monte_carlo",
        cochran_rule_triggered=True,
        cochran_reason="; ".join(reasons),
        statistic=float(chi2_stat),
        p_value=mc_p,
        min_expected=min_exp,
        pct_cells_below_5=pct_below_5,
        expected_frequencies=expected.tolist(),
    )


def two_way_anova(df: pd.DataFrame, value_col: str, factor_a: str, factor_b: str) -> AnovaResult:
    """Run Type-II Two-Way ANOVA with interaction term using statsmodels OLS."""
    for col in (value_col, factor_a, factor_b):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in dataframe")

    clean = df[[value_col, factor_a, factor_b]].dropna().copy()
    clean[value_col] = pd.to_numeric(clean[value_col], errors="coerce")
    clean = clean.dropna()
    if len(clean) < 6:
        raise ValueError("Two-Way ANOVA requires at least 6 valid observations")

    formula = f"Q('{value_col}') ~ C(Q('{factor_a}')) * C(Q('{factor_b}'))"
    model = ols(formula, data=clean).fit()
    table = sm.stats.anova_lm(model, typ=2)

    terms: list[AnovaTerm] = []
    for name, row in table.iterrows():
        f_val = row.get("F")
        p_val = row.get("PR(>F)")
        terms.append(
            AnovaTerm(
                term=str(name),
                sum_sq=float(row["sum_sq"]),
                df=float(row["df"]),
                f_stat=None if pd.isna(f_val) else float(f_val),
                p_value=None if pd.isna(p_val) else float(p_val),
            )
        )

    return AnovaResult(
        value_col=value_col,
        factor_a=factor_a,
        factor_b=factor_b,
        n_observations=len(clean),
        terms=terms,
    )
