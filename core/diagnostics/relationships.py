from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class CorrelatedPair:
    feature_a: str
    feature_b: str
    correlation: float

@dataclass
class RelationshipReport:
    correlation_matrix: pd.DataFrame
    high_correlation_pairs: list[CorrelatedPair]   # |r| >= 0.9
    leakage_suspects: list[CorrelatedPair]        # |r| >= 0.95 with a target-like column
    notes: str

def analyze_relationships(df: pd.DataFrame, target_column: str | None = None) -> RelationshipReport:
    """Computes Pearson correlation matrix and flags high-correlation pairs."""
    numeric_df = df.select_dtypes(include=["number"])

    if numeric_df.shape[1] < 2:
        empty_matrix = numeric_df.corr(numeric_only=True)
        return RelationshipReport(
            correlation_matrix=empty_matrix,
            high_correlation_pairs=[],
            leakage_suspects=[],
            notes="Fewer than 2 numeric columns—correlation analysis not possible."
        )

    corr_matrix = numeric_df.corr(numeric_only=True)

    # Find highly correlated feature pairs (|r| >= 0.9), excluding self-correlations
    high_pairs = []
    cols = corr_matrix.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if pd.notna(r) and abs(r) >= 0.9:
                high_pairs.append(CorrelatedPair(
                    feature_a=cols[i],
                    feature_b=cols[j],
                    correlation=round(float(r), 3)
                ))

    # Leakage suspects: features highly correlated with the target
    leakage = []
    if target_column and target_column in numeric_df.columns:
        for col in cols:
            if col == target_column:
                continue
            r = corr_matrix.loc[col, target_column]
            if pd.notna(r) and abs(r) >= 0.95:
                leakage.append(CorrelatedPair(
                    feature_a=col,
                    feature_b=target_column,
                    correlation=round(float(r), 3)
                ))

    notes = (
        "Pearson correlation only measures LINEAR relationships. "
        "A value near 0 does not prove two variables are unrelated. "
        "High correlation with the target is a LEAKAGE SUSPECT requiring manual review—it is not proof of leakage."
    )

    return RelationshipReport(
        correlation_matrix=corr_matrix,
        high_correlation_pairs=high_pairs,
        leakage_suspects=leakage,
        notes=notes
    )