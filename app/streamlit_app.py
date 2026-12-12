import streamlit as st
import pandas as pd
import sys
import os

# Add the parent directory to the path so we can import 'core'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.profiling import profile_dataset

st.title("DataSage: Dataset Diagnostics")

# Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Run our custom profiler engine
report = profile_dataset(df)

# --- Display the results ---
st.subheader("Dataset Overview")
st.write(f"**Rows:** {report.n_rows} | **Columns:** {report.n_cols} | **Memory:** {report.memory_mb} MB")

col1, col2 = st.columns(2)
with col1:
    st.write("**Numeric Columns:**")
    st.write(report.numeric_cols)
with col2:
    st.write("**Categorical Columns:**")
    st.write(report.categorical_cols)

st.subheader("Missing Values (%)")
# Convert to a dataframe so it displays nicely in a table
missing_df = pd.DataFrame(list(report.missing_pct.items()), columns=["Column", "Missing %"])
st.dataframe(missing_df)

st.subheader("Unique Values Count")
unique_df = pd.DataFrame(list(report.unique_counts.items()), columns=["Column", "Unique Count"])
st.dataframe(unique_df)