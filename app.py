import streamlit as st
from utils.data_loader import load_data, reset_data
from utils.data_explorer import show_data_overview
from utils.visualizer import show_histograms, show_correlation_matrix
from utils.preprocessor import (
    drop_columns,
    handle_missing_values,
    handle_outliers,
    encode_categorical,
    scale_features,
)
from utils.model_ui import show_model_section

st.set_page_config(page_title="ML App", layout="wide")
st.title("Machine Learning App")

# File upload
uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])

if uploaded_file is not None:
    # Load data with error handling
    df_original, df_processed = load_data(uploaded_file)
    
    # Only proceed if data loaded successfully
    if df_original is not None and df_processed is not None:
        st.success("File uploaded successfully!")
        
        # Data Overview
        show_data_overview(df_processed)
        
        # Histograms
        show_histograms(df_processed)
        
        # Reset button
        if st.button("🔄 Reset to Original Data"):
            reset_data(df_original)
        
        # Preprocessing
        st.header("🔧 Data Preprocessing")
        st.info("Note: Each preprocessing step is applied to the current state of the data. Changes are cumulative.")
        
        drop_columns(df_processed)
        handle_missing_values(df_processed)
        handle_outliers(df_processed)
        show_correlation_matrix(df_processed)
        encode_categorical(df_processed)
        scale_features(df_processed)
        
        # Select target column
        st.subheader("7. Select Target Column")
        target_column = st.selectbox(
            "Choose your target column (y):",
            options=df_processed.columns.tolist(),
            key="target_col"
        )
        
        # Show current processed data
        st.subheader("Current Processed Data")
        st.dataframe(df_processed.head(10))
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Rows", len(df_processed))
        with col2:
            st.metric("Current Columns", len(df_processed.columns))
        with col3:
            st.metric("Current Missing", df_processed.isnull().sum().sum())
        
        # Confirm and continue
        if st.button("✅ Confirm Preprocessing & Continue to Models"):
            feature_columns = [col for col in df_processed.columns if col != target_column]
            
            st.session_state['feature_columns'] = feature_columns
            st.session_state['target_column'] = target_column
            st.session_state['ready_for_models'] = True
            
            st.success("✓ Preprocessing complete! Ready for model training.")
            st.write(f"**Features (X)**: {feature_columns}")
            st.write(f"**Target (y)**: {target_column}")
        
        # Show models section if ready
        if st.session_state.get('ready_for_models', False):
            feature_columns = st.session_state['feature_columns']
            target_column = st.session_state['target_column']
            show_model_section(df_processed, feature_columns, target_column)
    else:
        st.warning("⚠️ Please upload a valid CSV file to continue.")
else:
    st.info("👆 Please upload a CSV file to get started.")