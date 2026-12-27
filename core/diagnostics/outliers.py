from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class OutlierColumnReport:
    column: str
    iqr_outlier_count: int
    iqr_outlier_pct: float
    zscore_outlier_count: int
    zscore_outlier_pct: float
    lower_bound_iqr: float
    upper_bound_iqr: float

@dataclass
class OutlierReport:
    numeric_columns_checked: list[str]
    per_column: list[OutlierColumnReport]
    recommendation: str
    notes: str

def analyze_outliers(df: pd.DataFrame) -> OutlierReport:
    """Detects outliers using IQR and Z-score on all numeric columns."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    per_column = []

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue  # Too few values for meaningful quartiles

        # --- IQR method ---
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_mask = (series < lower) | (series > upper)
        iqr_count = int(iqr_mask.sum())
        iqr_pct = round((iqr_count / len(series)) * 100, 2)

        # --- Z-score method ---
        mean = series.mean()
        std = series.std()
        if std > 0:
            z_scores = (series - mean) / std
            z_mask = z_scores.abs() > 3
            z_count = int(z_mask.sum())
            z_pct = round((z_count / len(series)) * 100, 2)
        else:
            z_count = 0
            z_pct = 0.0

        per_column.append(OutlierColumnReport(
            column=col,
            iqr_outlier_count=iqr_count,
            iqr_outlier_pct=iqr_pct,
            zscore_outlier_count=z_count,
            zscore_outlier_pct=z_pct,
            lower_bound_iqr=round(float(lower), 2),
            upper_bound_iqr=round(float(upper), 2),
        ))

    # Overall recommendation
    any_high = any(r.iqr_outlier_pct > 5 for r in per_column)
    if any_high:
        rec = "INVESTIGATE OUTLIERS"
        notes = "At least one numeric column has >5% outliers (by IQR). Investigate before modeling—outliers are not always errors, but extreme values can distort linear models and distance-based algorithms."
    else:
        rec = "LOW OUTLIER RISK"
        notes = "No numeric column exceeds 5% outlier rate by IQR. Tree-based models are naturally robust; other models may still be sensitive."

    return OutlierReport(
        numeric_columns_checked=numeric_cols,
        per_column=per_column,
        recommendation=rec,
        notes=notes
    )