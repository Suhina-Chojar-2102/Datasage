from dataclasses import dataclass
import pandas as pd

# 1. Define the structure of our report
@dataclass
class ProfileReport:
    n_rows: int
    n_cols: int
    memory_mb: float
    numeric_cols: list[str]
    categorical_cols: list[str]
    missing_pct: dict[str, float]
    unique_counts: dict[str, int]

# 2. Define the function that creates the report
def profile_dataset(df: pd.DataFrame) -> ProfileReport:
    """Takes a dataframe and returns a structured ProfileReport."""
    
    # Calculate memory (convert bytes to MB)
    memory_bytes = df.memory_usage(deep=True).sum()
    memory_mb = round(memory_bytes / (1024 * 1024), 2)

    # Split column types
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "str", "category"]).columns.tolist()

    # Calculate missing percentages (rounded to 2 decimals)
    missing_pct = (df.isna().mean() * 100).round(2).to_dict()

    # Calculate unique counts
    unique_counts = df.nunique().to_dict()

    # Return the structured dataclass
    return ProfileReport(
        n_rows=len(df),
        n_cols=len(df.columns),
        memory_mb=memory_mb,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        missing_pct=missing_pct,
        unique_counts=unique_counts
    )