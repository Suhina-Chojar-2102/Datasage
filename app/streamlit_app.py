import streamlit as st
import pandas as pd
import sys
import os

# 1. Project root on path BEFORE core imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.loader import load_uploaded_file, load_sample_titanic, get_excel_sheet_names
from core.profiling import profile_dataset
from core.diagnostics.missing import analyze_missing_data
from core.diagnostics.duplicates import analyze_duplicates
from core.diagnostics.outliers import analyze_outliers
from core.diagnostics.imbalance import analyze_imbalance
from core.diagnostics.relationships import analyze_relationships
from core.diagnostics.associations import analyze_categorical_associations
from core.diagnostics.leakage import analyze_leakage
from core.scoring import calculate_health_score
from core.consultant.context_builder import build_diagnostic_context
from core.consultant.llm import ask_consultant

st.set_page_config(page_title="DataSage", layout="wide")
st.title("DataSage: Dataset Diagnostics")
st.caption("Diagnose your data before it damages your model.")

# --- SIDEBAR: Data Source ---
with st.sidebar:
    st.header("Data Source")
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    use_sample = st.button("Use Titanic sample dataset")

    if "source" not in st.session_state:
        st.session_state.source = "sample"

    selected_sheet = None
    if uploaded_file is not None:
        st.session_state.source = "upload"
        sheet_names = get_excel_sheet_names(uploaded_file)
        if len(sheet_names) > 1:
            selected_sheet = st.selectbox("Select Excel sheet", options=sheet_names, index=0)
    elif use_sample:
        st.session_state.source = "sample"

# --- LOAD DATA ---
if st.session_state.source == "upload" and uploaded_file is not None:
    result = load_uploaded_file(uploaded_file, sheet_name=selected_sheet)
else:
    result = load_sample_titanic()

if result.error:
    st.error(result.error)
    st.stop()

df = result.df
sheet_note = (
    f" (sheet: `{result.selected_sheet}`, header row: {result.detected_header_row + 1})"
    if result.selected_sheet
    else ""
)
st.success(f"Loaded **{result.filename}**{sheet_note} — {df.shape[0]} rows × {df.shape[1]} columns")

# Run profiler ONCE here so all tabs can access it safely
report = profile_dataset(df)

# --- TABS ---
tab_overview, tab_quality, tab_relationships, tab_score, tab_consultant = st.tabs(
    ["📊 Overview", "🧹 Data Quality", "🔗 Feature Relationships", "🏥 Health Score", "🤖 AI Consultant"]
)

# ================= OVERVIEW =================
with tab_overview:
    st.subheader("Dataset Overview")
    st.write(f"**Rows:** {report.n_rows} | **Columns:** {report.n_cols} | **Memory:** {report.memory_mb} MB")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Numeric Columns:**")
        st.write(report.numeric_cols)
    with col2:
        st.write("**Categorical Columns:**")
        st.write(report.categorical_cols)

    st.subheader("First 5 Rows")
    st.dataframe(df.head())

    st.subheader("Column Data Types")
    st.dataframe(df.dtypes.astype(str).to_frame(name="Data Type"))

    st.subheader("Unique Values Count")
    unique_df = pd.DataFrame(list(report.unique_counts.items()), columns=["Column", "Unique Count"])
    st.dataframe(unique_df)

# ================= DATA QUALITY =================
with tab_quality:
    st.subheader("Missing Values (%)")
    missing_df = pd.DataFrame(list(report.missing_pct.items()), columns=["Column", "Missing %"])
    st.dataframe(missing_df)

    st.subheader("Missing Data Recommendations")
    missing_analysis = analyze_missing_data(df)
    if missing_analysis:
        analysis_data = [
            {
                "Column": r.column,
                "Missing %": f"{r.missing_pct}%",
                "Recommendation": r.recommendation,
                "Why?": r.reason
            }
            for r in missing_analysis
        ]
        st.table(analysis_data)
    else:
        st.success("No missing values detected.")

    st.divider()

    st.subheader("Duplicate Analysis")
    dup_report = analyze_duplicates(df)
    st.write(f"**Exact duplicate rows:** {dup_report.exact_duplicate_count} ({dup_report.exact_duplicate_pct}%)")
    st.write(f"**Recommendation:** {dup_report.recommendation}")
    st.info(dup_report.reason)

    if dup_report.subset_duplicates:
        st.write("**Columns with repeated values (not necessarily errors):**")
        subset_df = pd.DataFrame(
            list(dup_report.subset_duplicates.items()),
            columns=["Column", "Repeated Values Count"]
        )
        st.dataframe(subset_df)

    st.divider()

    st.subheader("Outlier Analysis (IQR vs Z-score)")
    outlier_report = analyze_outliers(df)
    st.write(f"**Recommendation:** {outlier_report.recommendation}")
    st.info(outlier_report.notes)

    if outlier_report.per_column:
        outlier_rows = [
            {
                "Column": r.column,
                "IQR Outliers": r.iqr_outlier_count,
                "IQR %": f"{r.iqr_outlier_pct}%",
                "Z-score Outliers": r.zscore_outlier_count,
                "Z-score %": f"{r.zscore_outlier_pct}%",
                "IQR Bounds": f"[{r.lower_bound_iqr}, {r.upper_bound_iqr}]",
            }
            for r in outlier_report.per_column
        ]
        st.dataframe(outlier_rows)

    st.divider()

    st.subheader("Class Imbalance Analysis")
    imb = analyze_imbalance(df)
    if imb.target_column is None:
        st.warning(imb.recommendation)
        st.info(imb.notes)
    else:
        st.write(f"**Analyzed target column:** `{imb.target_column}` (auto-detected)")
        if imb.candidate_targets:
            st.caption(f"All candidate target columns: {imb.candidate_targets}")
        st.write(f"**Severity:** {imb.severity}")
        st.write(f"**Imbalance ratio:** {imb.imbalance_ratio}:1")
        st.write(f"**Recommendation:** {imb.recommendation}")
        st.info(imb.notes)

        dist_df = pd.DataFrame([
            {"Class": d.class_value, "Count": d.count, "Percent": f"{d.pct}%"}
            for d in imb.distributions
        ])
        st.dataframe(dist_df)

    st.divider()

    st.subheader("Leakage Risk Flags")
    target_for_leakage = imb.target_column if imb.target_column is not None else None
    leak = analyze_leakage(df, target_column=target_for_leakage)

    if leak.flags:
        leak_df = pd.DataFrame([
            {"Column": f.column, "Severity": f.severity, "Reason": f.reason}
            for f in leak.flags
        ])
        st.dataframe(leak_df)
        st.warning("Potential leakage risks detected. Review each flag manually before modeling.")
    else:
        st.success("No heuristic leakage flags raised.")

    st.info(leak.notes)

# ================= FEATURE RELATIONSHIPS =================
with tab_relationships:
    st.subheader("Correlation Matrix (Pearson)")
    rel = analyze_relationships(df)

    if rel.correlation_matrix.empty:
        st.info(rel.notes)
    else:
        st.dataframe(rel.correlation_matrix.round(2))

        if rel.high_correlation_pairs:
            st.subheader("Highly Correlated Feature Pairs (|r| ≥ 0.9)")
            pairs_df = pd.DataFrame([
                {"Feature A": p.feature_a, "Feature B": p.feature_b, "Correlation": p.correlation}
                for p in rel.high_correlation_pairs
            ])
            st.dataframe(pairs_df)
            st.warning("High correlation between features can cause multicollinearity in linear models. Consider dropping one of each pair.")
        else:
            st.success("No feature pairs with |r| ≥ 0.9.")

        st.info(rel.notes)

        st.divider()

        st.subheader("Categorical Associations (Cramér's V)")
        assoc = analyze_categorical_associations(df)

        if assoc.associations:
            assoc_df = pd.DataFrame([
                {
                    "Feature A": a.feature_a,
                    "Feature B": a.feature_b,
                    "Cramér's V": a.cramers_v,
                }
                for a in assoc.associations
            ])
            st.dataframe(assoc_df)
            st.warning("Strong categorical associations detected (V ≥ 0.5). Check for redundancy.")
        else:
            st.success("No strong categorical associations detected (all V < 0.5).")

        st.info(assoc.notes)

# ================= HEALTH SCORE =================
with tab_score:
    health = calculate_health_score(df)
    st.subheader("Dataset Health Score")
    if health.overall is not None:
        st.metric("Overall Score", f"{health.overall}/100")
    st.write("Breakdown:")
    for cat in health.categories:
        if cat.score is not None:
            st.write(f"**{cat.name}:** {cat.score}/100 — {cat.explanation}")
        else:
            st.write(f"**{cat.name}:** Not assessed — {cat.explanation}")
    st.caption(health.notes)

# ================= AI CONSULTANT =================
with tab_consultant:
    st.subheader("AI Dataset Consultant")
    st.caption("Ask questions about this dataset. Answers are grounded in the diagnostics computed above.")

    with st.spinner("Building diagnostic context..."):
        diagnostic_context = build_diagnostic_context(df)

    with st.expander("View diagnostic context sent to the AI"):
        st.code(diagnostic_context, language="text")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask about this dataset...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = ""

        with st.chat_message("assistant"):
            with st.spinner("Consulting DataSage..."):
                answer = ask_consultant(user_question, diagnostic_context, api_key)
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})