import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def show_histograms(df):
    """Display histogram visualizations"""
    st.subheader("📊 Data Distribution (Histograms)")

    viz_option = st.radio(
        "Choose visualization:",
        ["Single Column", "All Columns", "Compare Multiple Columns"],
        key="viz_option",
    )

    if viz_option == "Single Column":
        _show_single_histogram(df)
    elif viz_option == "All Columns":
        _show_all_histograms(df)
    elif viz_option == "Compare Multiple Columns":
        _show_comparison_histograms(df)


def _show_single_histogram(df):
    """Show histogram for a single column"""
    selected_col = st.selectbox(
        "Select column to visualize:", options=df.columns.tolist(), key="hist_col"
    )

    if selected_col:
        if pd.api.types.is_numeric_dtype(df[selected_col]):
            # Numeric histogram
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df[selected_col].dropna(), bins=30, edgecolor="black", alpha=0.7)
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frequency")
            ax.set_title(f"Distribution of {selected_col}")
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig)
            plt.close()

            # Show statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"{df[selected_col].mean():.2f}")
            with col2:
                st.metric("Median", f"{df[selected_col].median():.2f}")
            with col3:
                st.metric("Std Dev", f"{df[selected_col].std():.2f}")
            with col4:
                st.metric(
                    "Range", f"{df[selected_col].max() - df[selected_col].min():.2f}"
                )
        else:
            # Categorical bar chart
            value_counts = df[selected_col].value_counts()

            fig, ax = plt.subplots(figsize=(10, 6))
            value_counts.plot(kind="bar", ax=ax, edgecolor="black", alpha=0.7)
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frequency")
            ax.set_title(f"Distribution of {selected_col}")
            ax.grid(axis="y", alpha=0.3)
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)
            plt.close()

            # Show value counts table
            st.write("**Value Counts:**")
            value_counts_df = pd.DataFrame(
                {
                    "Value": value_counts.index,
                    "Count": value_counts.values,
                    "Percentage": (value_counts.values / len(df) * 100).round(2),
                }
            )
            st.dataframe(value_counts_df)


def _show_all_histograms(df):
    """Show histograms for all columns"""
    st.info(
        "Showing histograms for all columns (this may take a moment for large datasets)"
    )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Plot numeric columns
    if numeric_cols:
        st.write("**Numeric Columns:**")
        n_cols = 2
        n_rows = int(np.ceil(len(numeric_cols) / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for idx, col in enumerate(numeric_cols):
            axes[idx].hist(df[col].dropna(), bins=30, edgecolor="black", alpha=0.7)
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel("Frequency")
            axes[idx].set_title(f"{col}")
            axes[idx].grid(axis="y", alpha=0.3)

        for idx in range(len(numeric_cols), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Plot categorical columns
    if categorical_cols:
        st.write("**Categorical Columns:**")

        for col in categorical_cols:
            value_counts = df[col].value_counts().head(20)

            fig, ax = plt.subplots(figsize=(10, 5))
            value_counts.plot(kind="bar", ax=ax, edgecolor="black", alpha=0.7)
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.set_title(f"{col}")
            ax.grid(axis="y", alpha=0.3)
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)
            plt.close()


def _show_comparison_histograms(df):
    """Show comparison of multiple columns"""
    cols_to_compare = st.multiselect(
        "Select columns to compare (numeric only):",
        options=df.select_dtypes(include=[np.number]).columns.tolist(),
        key="compare_cols",
    )

    if len(cols_to_compare) >= 2:
        comparison_type = st.radio(
            "Comparison type:",
            ["Overlaid Histograms", "Side-by-Side Histograms"],
            key="comparison_type",
        )

        if comparison_type == "Overlaid Histograms":
            fig, ax = plt.subplots(figsize=(12, 6))

            for col in cols_to_compare:
                ax.hist(
                    df[col].dropna(), bins=30, alpha=0.5, label=col, edgecolor="black"
                )

            ax.set_xlabel("Value")
            ax.set_ylabel("Frequency")
            ax.set_title("Overlaid Distribution Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig)
            plt.close()

        else:  # Side-by-Side
            n_cols = len(cols_to_compare)
            fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))

            if n_cols == 1:
                axes = [axes]

            for idx, col in enumerate(cols_to_compare):
                axes[idx].hist(df[col].dropna(), bins=30, edgecolor="black", alpha=0.7)
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel("Frequency")
                axes[idx].set_title(f"{col}")
                axes[idx].grid(axis="y", alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    elif len(cols_to_compare) == 1:
        st.warning("Please select at least 2 columns to compare")


def show_correlation_matrix(df):
    """Display correlation heatmap"""
    st.subheader("4. Correlation Analysis")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) > 1:
        if st.checkbox("Show Correlation Matrix"):
            corr = df[numeric_cols].corr()

            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax, fmt=".2f")
            st.pyplot(fig)
            plt.close()

            st.write("Correlation with each feature:")
            st.dataframe(corr.style.background_gradient(cmap="coolwarm", axis=None))
