import streamlit as st
import pandas as pd


def show_data_overview(df):
    """Display basic data information"""
    st.header("📊 Data Overview")

    # Basic metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", len(df))
    with col2:
        st.metric("Columns", len(df.columns))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())

    # Data preview
    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    # Data types - FIX: Convert dtypes to strings
    st.subheader("Column Data Types")
    dtype_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(dtype) for dtype in df.dtypes.values],  # ← Convert to string
            "Non-Null Count": df.count().values,
            "Null Count": df.isnull().sum().values,
        }
    )
    st.dataframe(dtype_df)

    # Statistical summary
    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

    # Missing values details
    if df.isnull().sum().sum() > 0:
        st.subheader("Missing Values Details")
        missing_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": df.isnull().sum().values,
                "Percentage": (df.isnull().sum().values / len(df) * 100).round(2),
            }
        )
        missing_df = missing_df[missing_df["Missing Count"] > 0]
        st.dataframe(missing_df)
