from dataclasses import dataclass
import pandas as pd

@dataclass
class ClassDistribution:
    class_value: str
    count: int
    pct: float

@dataclass
class ImbalanceReport:
    candidate_targets: list[str]          # columns that look like classification targets
    target_column: str | None             # the one we analyzed (first candidate, or user-specified)
    distributions: list[ClassDistribution]
    imbalance_ratio: float | None         # majority_count / minority_count
    severity: str                         # "Balanced", "Moderate", "Severe", or "N/A"
    recommendation: str
    notes: str

def _looks_like_classification_target(series: pd.Series) -> bool:
    """Heuristic: categorical or low-cardinality integer, with 2-10 unique values."""
    n_unique = series.nunique(dropna=True)
    if n_unique < 2 or n_unique > 10:
        return False
    # Accept object/category or integer (not float — targets are usually discrete)
    if series.dtype == "object" or str(series.dtype) == "category":
        return True
    if pd.api.types.is_integer_dtype(series):
        return True
    return False

def analyze_imbalance(df: pd.DataFrame, target_column: str | None = None) -> ImbalanceReport:
    """Detects class imbalance on a candidate classification target."""
    # 1. Find candidate target columns
    candidates = [col for col in df.columns if _looks_like_classification_target(df[col])]

    # 2. Pick the target to analyze
    if target_column and target_column in df.columns:
        target = target_column
    elif candidates:
        target = candidates[0]
    else:
        return ImbalanceReport(
            candidate_targets=[],
            target_column=None,
            distributions=[],
            imbalance_ratio=None,
            severity="N/A",
            recommendation="NO CLASSIFICATION TARGET DETECTED",
            notes="No column with 2–10 unique values was found. This may be a regression problem, or the target column needs to be specified manually."
        )

    # 3. Compute class distribution
    series = df[target].dropna()
    total = len(series)
    value_counts = series.value_counts()
    distributions = [
        ClassDistribution(
            class_value=str(val),
            count=int(cnt),
            pct=round((cnt / total) * 100, 2)
        )
        for val, cnt in value_counts.items()
    ]

    # 4. Compute imbalance ratio and severity
    majority = int(value_counts.iloc[0])
    minority = int(value_counts.iloc[-1])
    imbalance_ratio = round(majority / minority, 2) if minority > 0 else None

    minority_pct = round((minority / total) * 100, 2)

    if len(value_counts) == 2 and minority_pct >= 40:
        severity = "Balanced"
        rec = "NO ACTION NEEDED"
        notes = f"Classes are reasonably balanced (minority class is {minority_pct}% of data)."
    elif minority_pct >= 40:
        severity = "Balanced"
        rec = "NO ACTION NEEDED"
        notes = f"Minority class is {minority_pct}% of data—balanced enough for most models."
    elif minority_pct >= 10:
        severity = "Moderate"
        rec = "CONSIDER CLASS WEIGHTING"
        notes = f"Minority class is {minority_pct}% of data. Class weighting (e.g., class_weight='balanced') is usually enough. Avoid resampling until you've tried weighting."
    else:
        severity = "Severe"
        rec = "RESAMPLING + SPECIALIZED METRICS REQUIRED"
        notes = f"Minority class is only {minority_pct}% of data. Accuracy will be misleading. Consider SMOTE/oversampling, and evaluate with F1 or PR-AUC instead of accuracy."

    return ImbalanceReport(
        candidate_targets=candidates,
        target_column=target,
        distributions=distributions,
        imbalance_ratio=imbalance_ratio,
        severity=severity,
        recommendation=rec,
        notes=notes
    )