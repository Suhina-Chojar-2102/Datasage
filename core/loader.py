from dataclasses import dataclass
from typing import Optional
import pandas as pd

EXCEL_ERROR_VALUES = ["NA", "#DIV/0!", "#VALUE!", "#N/A", "#REF!", "#NAME?", "#NUM!", ""]

@dataclass
class LoadResult:
    df: Optional[pd.DataFrame]
    error: Optional[str]
    filename: str
    source: str
    sheet_names: list[str]
    selected_sheet: Optional[str]
    detected_header_row: Optional[int]

def get_excel_sheet_names(uploaded_file) -> list[str]:
    """Returns the list of sheet names in an uploaded Excel file, or [] for CSV."""
    if uploaded_file is None:
        return []
    lower = uploaded_file.name.lower()
    if lower.endswith(".csv"):
        return []
    try:
        uploaded_file.seek(0)
        xls = pd.ExcelFile(uploaded_file, engine="xlrd" if lower.endswith(".xls") else "openpyxl")
        names = xls.sheet_names
        xls.close()
        uploaded_file.seek(0)
        return names
    except Exception:
        return []

def _detect_header_row(uploaded_file, sheet_name: str, engine: str) -> int:
    """Reads the sheet raw (header=None) and finds the row that looks like the real column header."""
    uploaded_file.seek(0)
    raw = pd.read_excel(
        uploaded_file,
        sheet_name=sheet_name,
        header=None,
        engine=engine,
        nrows=25,
        na_values=EXCEL_ERROR_VALUES,
    )
    best_row = 0
    best_score = -1.0

    for idx in range(len(raw)):
        row = raw.iloc[idx]
        total = len(row)
        if total == 0:
            continue
        non_null = row.notna().sum()
        # Convert non-null cells to string to check if they look like text labels
        as_str = row.dropna().astype(str)
        text_like = as_str.str.contains(r"[A-Za-z]", regex=True).mean() if len(as_str) else 0
        # Header rows usually have a high fraction of non-null, text-like cells
        # and appear before mostly-numeric data rows.
        score = (non_null / total) * 0.6 + text_like * 0.4
        if score > best_score:
            best_score = score
            best_row = idx

    return best_row

def load_uploaded_file(uploaded_file, sheet_name: Optional[str] = None) -> LoadResult:
    """Safely loads a CSV or Excel file, auto-detecting header row for Excel."""
    if uploaded_file is None:
        return LoadResult(df=None, error="No file uploaded.", filename="", source="upload",
                          sheet_names=[], selected_sheet=None, detected_header_row=None)

    filename = uploaded_file.name
    lower = filename.lower()
    uploaded_file.seek(0)

    try:
        if lower.endswith(".csv"):
            try:
                df = pd.read_csv(uploaded_file, na_values=EXCEL_ERROR_VALUES)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin-1", na_values=EXCEL_ERROR_VALUES)
            sheets = []
            selected = None
            header_row = 0
        elif lower.endswith((".xlsx", ".xls")):
            engine = "xlrd" if lower.endswith(".xls") else "openpyxl"
            uploaded_file.seek(0)
            xls = pd.ExcelFile(uploaded_file, engine=engine)
            sheets = xls.sheet_names
            selected = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
            xls.close()

            # Auto-detect header row on the chosen sheet
            header_row = _detect_header_row(uploaded_file, selected, engine)

            uploaded_file.seek(0)
            df = pd.read_excel(
                uploaded_file,
                sheet_name=selected,
                header=header_row,
                engine=engine,
                na_values=EXCEL_ERROR_VALUES,
            )
        else:
            return LoadResult(
                df=None,
                error=f"Unsupported file type: '{filename}'. Please upload a .csv, .xlsx, or .xls file.",
                filename=filename, source="upload", sheet_names=[], selected_sheet=None, detected_header_row=None
            )

        if df is None or df.empty:
            return LoadResult(
                df=None,
                error="The file was read but contains no data (0 rows or 0 columns).",
                filename=filename, source="upload", sheet_names=sheets, selected_sheet=selected, detected_header_row=header_row
            )

        # Clean up unnamed/empty columns
        df = df.dropna(how="all").dropna(axis=1, how="all")
        # Rename unnamed columns if they still have data
        df.columns = [str(c).strip() if not str(c).startswith("Unnamed:") else f"column_{i+1}"
                      for i, c in enumerate(df.columns)]

        return LoadResult(
            df=df, error=None, filename=filename, source="upload",
            sheet_names=sheets, selected_sheet=selected, detected_header_row=header_row
        )

    except Exception as e:
        return LoadResult(
            df=None,
            error=f"Could not read '{filename}': {type(e).__name__}: {e}",
            filename=filename, source="upload", sheet_names=[], selected_sheet=None, detected_header_row=None
        )

def load_sample_titanic() -> LoadResult:
    """Loads the built-in Titanic sample dataset."""
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        df = pd.read_csv(url)
        return LoadResult(
            df=df, error=None, filename="titanic.csv (sample)", source="sample",
            sheet_names=[], selected_sheet=None, detected_header_row=0
        )
    except Exception as e:
        return LoadResult(
            df=None, error=f"Could not load sample dataset: {type(e).__name__}: {e}",
            filename="titanic.csv", source="sample", sheet_names=[], selected_sheet=None, detected_header_row=None
        )