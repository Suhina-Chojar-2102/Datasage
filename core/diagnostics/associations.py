from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class CategoricalAssociation:
    feature_a: str
    feature_b: str
    cramers_v: float

@dataclass
class AssociationReport:
    associations: list[CategoricalAssociation]
    notes: str

def _cramers_v(series_a: pd.Series, series_b: pd.Series) -> float:
    """Compute Cramér's V between two categorical series."""
    # Drop rows where either value is missing
    mask = series_a.notna() & series_b.notna()
    a = series_a[mask]
    b = series_b[mask]
    n = len(a)
    if n == 0:
        return 0.0

    # Build contingency table
    contingency = pd.crosstab(a, b)
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return 0.0

    # Chi-square statistic
    chi2 = 0.0
    row_sums = contingency.sum(axis=1)
    col_sums = contingency.sum(axis=0)
    for i in range(contingency.shape[0]):
        for j in range(contingency.shape[1]):
            observed = contingency.iloc[i, j]
            expected = (row_sums.iloc[i] * col_sums.iloc[j]) / n
            if expected > 0:
                chi2 += ((observed - expected) ** 2) / expected

    # Cramér's V
    denom = n * (min(contingency.shape) - 1)
    if denom <= 0:
        return 0.0
    return round(float(np.sqrt(chi2 / denom)), 3)

def analyze_categorical_associations(df: pd.DataFrame, threshold: float = 0.5) -> AssociationReport:
    """Finds strongly associated categorical column pairs using Cramér's V."""
    # Pick low-cardinality categorical columns (ignore ID-like/high-cardinality text)
    cat_cols = []
    for col in df.select_dtypes(include=["object", "str", "category"]).columns:
        n_unique = df[col].nunique(dropna=True)
        if 2 <= n_unique <= 20:
            cat_cols.append(col)

    associations = []
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            col_a = cat_cols[i]
            col_b = cat_cols[j]
            v = _cramers_v(df[col_a], df[col_b])
            if v >= threshold:
                associations.append(CategoricalAssociation(
                    feature_a=col_a,
                    feature_b=col_b,
                    cramers_v=v
                ))

    # Sort descending by strength
    associations.sort(key=lambda x: x.cramers_v, reverse=True)

    notes = (
        "Cramér's V measures association between categorical variables (0 = none, 1 = perfect). "
        "It is based on the chi-square statistic and does not imply causation. "
        "High association between two features can indicate redundancy (similar to multicollinearity). "
        "High association with a target can be a useful predictor OR a leakage suspect—investigate."
    )

    return AssociationReport(associations=associations, notes=notes)