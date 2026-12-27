from dataclasses import dataclass
import pandas as pd

@dataclass
class DuplicateReport:
    total_rows: int
    exact_duplicate_count: int
    exact_duplicate_pct: float
    subset_duplicates: dict[str, int]   # column_name -> count of duplicated values in that column
    recommendation: str
    reason: str

def analyze_duplicates(df: pd.DataFrame) -> DuplicateReport:
    """Detects exact and subset duplicates and gives a recommendation."""
    total_rows = len(df)
    
    # 1. Exact duplicates (entire row identical)
    exact_count = int(df.duplicated().sum())
    exact_pct = round((exact_count / total_rows) * 100, 2) if total_rows else 0.0

    # 2. Subset duplicates: check each column for repeated values
    # (high repeats in ID-like columns are not duplicates; high repeats in Name/Ticket might be)
    subset_dups = {}
    for col in df.columns:
        # Count rows where this column's value appears more than once
        dup_in_col = int(df[col].duplicated().sum())
        if dup_in_col > 0:
            subset_dups[col] = dup_in_col

    # 3. Recommendation
    if exact_pct == 0:
        rec = "NO ACTION NEEDED"
        reason = "No exact duplicate rows detected. Note: duplicate values within a column may be normal (e.g., multiple passengers sharing a ticket)."
    elif exact_pct > 5:
        rec = "REMOVE DUPLICATES (investigate first)"
        reason = f"{exact_pct}% of rows are exact duplicates. This is high and can cause train/test leakage. Drop duplicates before modeling, but first confirm they are genuine repeats, not legitimate repeated measurements."
    else:
        rec = "INVESTIGATE & LIKELY REMOVE"
        reason = f"{exact_pct}% of rows are exact duplicates. Low but nonzero—check whether these are genuine duplicates before dropping."

    return DuplicateReport(
        total_rows=total_rows,
        exact_duplicate_count=exact_count,
        exact_duplicate_pct=exact_pct,
        subset_duplicates=subset_dups,
        recommendation=rec,
        reason=reason
    )