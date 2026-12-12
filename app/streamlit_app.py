import streamlit as st
import pandas as pd

st.title("DataSage: Dataset Diagnostics")
st.write("Welcome to the intelligent dataset auditing platform.")

# 1. Load a dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# 2. Show the shape
st.subheader("Dataset Shape")
st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# 3. Show the first 5 rows
st.subheader("First 5 Rows")
st.dataframe(df.head())

# 4. Show column data types
st.subheader("Column Data Types")
# We use .astype(str) so Streamlit displays it nicely as a table
st.dataframe(df.dtypes.astype(str).to_frame(name="Data Type"))