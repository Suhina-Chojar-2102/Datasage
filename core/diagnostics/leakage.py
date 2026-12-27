from dataclasses import dataclass
import pandas as pd

@dataclass
class LeakageFlag:
    column: str
    reason: str
    severity: str  # "High", "Medium", "Low"

@dataclass
class LeakageReport:
    flags: list[LeakageFlag]
    notes: str

def analyze_leakage(df: pd.DataFrame, target_column: str | None = None) -> LeakageReport:
    """Flags potential leakage risks. NEVER claims proof."""
    flags = []
    cols = df.columns.tolist()
    flagged_cols = set()

    # Heuristic 1: Feature name contains target name (or vice versa)
    if target_column and target_column in cols:
        t_lower = target_column.lower()
        for col in cols:
            if col == target_column or col in flagged_cols:
                continue
            c_lower = col.lower()
            if t_lower in c_lower and len(t_lower) >= 3:
                flags.append(LeakageFlag(
                    column=col,
                    reason=f"Column name '{col}' contains the target name '{target_column}' — possible target-derived feature.",
                    severity="High"
                ))
                flagged_cols.add(col)

    # Heuristic 2: Numeric feature nearly perfectly correlated with numeric target
    if target_column and target_column in cols:
        if pd.api.types.is_numeric_dtype(df[target_column]):
            numeric_df = df.select_dtypes(include=["number"])
            if target_column in numeric_df.columns and numeric_df.shape[1] >= 2:
                corr = numeric_df.corr(numeric_only=True)[target_column]
                for col in corr.index:
                    if col == target_column or col in flagged_cols:
                        continue
                    r = corr[col]
                    if pd.notna(r) and abs(r) >= 0.95:
                        flags.append(LeakageFlag(
                            column=col,
                            reason=f"Feature '{col}' has near-perfect correlation ({r:.3f}) with target '{target_column}'. Could be a target proxy, or a genuinely very strong predictor. Investigate.",
                            severity="High"
                        ))
                        flagged_cols.add(col)

    # Heuristic 3: ID-like columns or high-cardinality text columns (deduplicated)
    for col in cols:
        if col in flagged_cols:
            continue
        n_unique = df[col].nunique(dropna=True)
        if len(df) > 10 and n_unique >= len(df) * 0.95:
            if pd.api.types.is_numeric_dtype(df[col]):
                flags.append(LeakageFlag(
                    column=col,
                    reason=f"Column '{col}' has {n_unique} unique values out of {len(df)} rows — looks like a numeric identifier. Identifiers usually shouldn't be model features.",
                    severity="Medium"
                ))
            else:
                flags.append(LeakageFlag(
                    column=col,
                    reason=f"Text column '{col}' has {n_unique} unique values out of {len(df)} rows. If it identifies each row, it cannot generalize to new data.",
                    severity="Medium"
                ))
            flagged_cols.add(col)

    # Heuristic 4: Datetime columns (temporal split leakage risk)
    for col in cols:
        if col in flagged_cols:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            flags.append(LeakageFlag(
                column=col,
                reason=f"Column '{col}' is datetime. Ensure train/test splits respect time order to avoid temporal leakage.",
                severity="Medium"
            ))
            flagged_cols.add(col)

    notes = (
        "These are HEURISTIC FLAGS, not proof of leakage. Statistical correlation alone "
        "never proves leakage—a feature might be a genuine strong predictor. Every flag "
        "must be manually reviewed by someone who understands how the dataset was collected."
    )

    return LeakageReport(flags=flags, notes=notes)