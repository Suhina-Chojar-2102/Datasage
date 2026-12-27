from dataclasses import dataclass
from typing import Optional
import pandas as pd

from core.diagnostics.missing import analyze_missing_data
from core.diagnostics.duplicates import analyze_duplicates
from core.diagnostics.outliers import analyze_outliers

@dataclass
class CategoryScore:
    name: str
    score: Optional[float]   # None = not assessed
    weight: float
    explanation: str

@dataclass
class HealthScore:
    overall: Optional[float]
    categories: list[CategoryScore]
    notes: str

def _consistency_score(df: pd.DataFrame) -> tuple[float, str]:
    """Checks for mixed-type / format issues in object columns."""
    object_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    if not object_cols:
        return 100.0, "No object/string columns to check for format inconsistency."

    suspicious_cols = []
    for col in object_cols:
        series = df[col].dropna().astype(str)
        if len(series) == 0:
            continue
        # Check if >= 80% of non-null values can be parsed as numbers
        # (a sign the column should probably be numeric, e.g., '1,000' or currency)
        numeric_parseable = pd.to_numeric(series.str.replace(",", "").str.replace("$", ""), errors="coerce").notna().mean()
        if numeric_parseable >= 0.8:
            suspicious_cols.append(col)

    penalty = len(suspicious_cols) * 10
    score = max(0.0, 100.0 - penalty)
    if suspicious_cols:
        explanation = f"{len(suspicious_cols)} text column(s) look numeric (e.g., {suspicious_cols[:3]}). Score = 100 − (10 × suspicious columns)."
    else:
        explanation = "No numeric-looking text columns detected. Score = 100."
    return round(score, 2), explanation

def _statistical_quality_score(df: pd.DataFrame) -> tuple[float, str]:
    """Penalizes high outlier rates and near-zero-variance numeric columns."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        return 100.0, "No numeric columns to assess for statistical quality."

    # Outlier penalty: average IQR outlier %
    outlier_report = analyze_outliers(df)
    if outlier_report.per_column:
        avg_outlier_pct = sum(r.iqr_outlier_pct for r in outlier_report.per_column) / len(outlier_report.per_column)
    else:
        avg_outlier_pct = 0.0
    outlier_penalty = min(avg_outlier_pct, 30.0)  # cap at 30 points

    # Near-zero variance penalty
    low_var_cols = []
    for col in numeric_cols:
        if df[col].nunique(dropna=True) <= 1:
            low_var_cols.append(col)
    low_var_penalty = len(low_var_cols) * 5

    score = max(0.0, 100.0 - outlier_penalty - low_var_penalty)
    explanation = (
        f"Avg IQR outlier rate: {avg_outlier_pct:.2f}% (penalty capped at 30). "
        f"Near-zero-variance numeric columns: {len(low_var_cols)} (penalty 5 each). "
        f"Score = 100 − penalties."
    )
    return round(score, 2), explanation

def calculate_health_score(df: pd.DataFrame) -> HealthScore:
    """Transparent health score. Only assessed categories are averaged."""
    categories = []

    # --- Completeness ---
    missing_reports = analyze_missing_data(df)
    total_cells = df.shape[0] * df.shape[1]
    total_missing_cells = sum(r.missing_count for r in missing_reports)
    missing_pct = (total_missing_cells / total_cells) * 100 if total_cells else 0.0
    completeness = round(100 - missing_pct, 2)
    categories.append(CategoryScore(
        name="Completeness",
        score=completeness,
        weight=1.0,
        explanation=f"{missing_pct:.2f}% of all cells are missing. Score = 100 − missing%."
    ))

    # --- Uniqueness ---
    dup_report = analyze_duplicates(df)
    uniqueness = round(100 - dup_report.exact_duplicate_pct, 2)
    categories.append(CategoryScore(
        name="Uniqueness",
        score=uniqueness,
        weight=1.0,
        explanation=f"{dup_report.exact_duplicate_pct}% exact duplicate rows. Score = 100 − duplicate%."
    ))

    # --- Consistency ---
    consistency, consistency_expl = _consistency_score(df)
    categories.append(CategoryScore(
        name="Consistency",
        score=consistency,
        weight=1.0,
        explanation=consistency_expl
    ))

    # --- Statistical Quality ---
    stat_quality, stat_expl = _statistical_quality_score(df)
    categories.append(CategoryScore(
        name="Statistical Quality",
        score=stat_quality,
        weight=1.0,
        explanation=stat_expl
    ))

    # --- Overall: weighted average of assessed only ---
    assessed = [c for c in categories if c.score is not None]
    if assessed:
        total_weight = sum(c.weight for c in assessed)
        overall = round(sum(c.score * c.weight for c in assessed) / total_weight, 2)
    else:
        overall = None

    notes = (
        "Only assessed categories are included in the overall score. "
        "Unassessed categories are excluded, not scored as zero or full marks. "
        "Leakage and fairness are reported separately as warning/status flags."
    )

    return HealthScore(overall=overall, categories=categories, notes=notes)