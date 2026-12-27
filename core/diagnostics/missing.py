from dataclasses import dataclass
import pandas as pd

@dataclass
class MissingReport:
    column: str
    missing_count: int
    missing_pct: float
    recommendation: str
    reason: str

def analyze_missing_data(df: pd.DataFrame) -> list[MissingReport]:
    """Analyzes missing data and returns a recommendation for each column."""
    reports = []
    total_rows = len(df)

    for col in df.columns:
        missing_count = df[col].isna().sum()
        if missing_count == 0:
            continue # Skip columns with no missing data

        missing_pct = (missing_count / total_rows) * 100

        # --- The Logic Engine ---
        if missing_pct > 50:
            rec = "DROP COLUMN"
            reason = "More than 50% of the data is missing. Imputation would introduce too much bias."
        elif missing_pct > 0 and df[col].dtype in ['float64', 'int64']:
            rec = "IMPUTE MEDIAN"
            reason = "Numeric column with missing values. Median is robust against outliers."
        elif missing_pct > 0:
            rec = "IMPUTE MODE"
            reason = "Categorical column with missing values. Mode (most frequent) is standard."
        
        reports.append(MissingReport(
            column=col,
            missing_count=missing_count,
            missing_pct=round(missing_pct, 2),
            recommendation=rec,
            reason=reason
        ))

    # Sort by highest missing percentage first
    return sorted(reports, key=lambda x: x.missing_pct, reverse=True)