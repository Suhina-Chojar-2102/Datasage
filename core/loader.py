from dataclasses import dataclass
from typing import Optional
import pandas as pd
import io

@dataclass
class LoadResult:
    df: Optional[pd.DataFrame]
    error: Optional[str]
    filename: str
    source: str  # "upload" or "sample"

def load_uploaded_file(uploaded_file) -> LoadResult:
    """Safely loads a CSV or Excel file from a Streamlit UploadedFile."""
    if uploaded_file is None:
        return LoadResult(df=None, error="No file uploaded.", filename="", source="upload")

    filename = uploaded_file.name
    lower = filename.lower()

    try:
        if lower.endswith(".csv"):
            # Try UTF-8 first, fall back to latin-1 for weird encodings
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin-1")
        elif lower.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file, engine="openpyxl")
	elif lower.endswith(".xls"):
	    df = pd.read_excel(uploaded_file, engine="xlrd")
        else:
            return LoadResult(
                df=None,
                error=f"Unsupported file type: '{filename}'. Please upload a .csv or .xlsx file.",
                filename=filename,
                source="upload"
            )

        if df is None or df.empty:
            return LoadResult(
                df=None,
                error="The file was read but contains no data (0 rows or 0 columns).",
                filename=filename,
                source="upload"
            )

        return LoadResult(df=df, error=None, filename=filename, source="upload")

    except Exception as e:
        return LoadResult(
            df=None,
            error=f"Could not read '{filename}': {type(e).__name__}: {e}",
            filename=filename,
            source="upload"
        )

def load_sample_titanic() -> LoadResult:
    """Loads the built-in Titanic sample dataset."""
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        df = pd.read_csv(url)
        return LoadResult(df=df, error=None, filename="titanic.csv (sample)", source="sample")
    except Exception as e:
        return LoadResult(
            df=None,
            error=f"Could not load sample dataset: {type(e).__name__}: {e}",
            filename="titanic.csv",
            source="sample"
        )