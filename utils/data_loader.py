import streamlit as st
import pandas as pd
import hashlib
import numpy as np

def get_file_hash(uploaded_file):
    """Generate a hash of the uploaded file to detect changes"""
    uploaded_file.seek(0)
    file_hash = hashlib.md5(uploaded_file.read()).hexdigest()
    uploaded_file.seek(0)
    return file_hash

def preprocess_missing_indicators(df):
    """Convert various missing value indicators to actual NaN"""
    # Define patterns that should be treated as missing
    missing_patterns = [
        '?',           # Question mark
        '',            # Empty string
        ' ',           # Single space
        'NA',          # NA
        'N/A',         # N/A
        'na',          # lowercase na
        'n/a',         # lowercase n/a
        'null',        # null
        'NULL',        # NULL
        'None',        # None
        'NONE',        # NONE
        '-',           # Dash
        '--',          # Double dash
    ]
    
    # Replace in the entire dataframe
    df_cleaned = df.replace(missing_patterns, np.nan)
    
    # Also handle whitespace-only strings
    df_cleaned = df_cleaned.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    df_cleaned = df_cleaned.replace('', np.nan)
    
    return df_cleaned

def load_data(uploaded_file):
    """Load CSV file and initialize session state"""
    # Check if file is actually uploaded and has content
    if uploaded_file is None:
        return None, None
    
    # Reset file pointer to beginning
    uploaded_file.seek(0)
    
    # Check if file has content
    if uploaded_file.size == 0:
        st.error("The uploaded file is empty. Please upload a valid CSV file.")
        return None, None
    
    try:
        # Get hash of current file
        current_file_hash = get_file_hash(uploaded_file)

        df = pd.read_csv(uploaded_file)
        df = preprocess_missing_indicators(df)
        # Check if this is a new file (different from the previous one)
        if 'file_hash' not in st.session_state or st.session_state['file_hash'] != current_file_hash:
            # New file detected - reset everything
            st.session_state['file_hash'] = current_file_hash
            st.session_state['df_processed'] = df.copy()
            
            # Clear model-related session state
            if 'ready_for_models' in st.session_state:
                del st.session_state['ready_for_models']
            if 'feature_columns' in st.session_state:
                del st.session_state['feature_columns']
            if 'target_column' in st.session_state:
                del st.session_state['target_column']
            
            st.info("🔄 New file detected - session reset!")
            uploaded_file.seek(0)
        
        df_original = df
        df_processed = st.session_state['df_processed']
        
        return df_original, df_processed
    
    except pd.errors.EmptyDataError:
        st.error("The CSV file appears to be empty or improperly formatted.")
        return None, None
    except Exception as e:
        st.error(f"Error reading CSV file: {str(e)}")
        return None, None

def reset_data(df_original):
    """Reset processed data to original"""
    if df_original is not None:
        st.session_state['df_processed'] = df_original.copy()
        
        # Clear model-related session state when resetting
        if 'ready_for_models' in st.session_state:
            del st.session_state['ready_for_models']
        if 'feature_columns' in st.session_state:
            del st.session_state['feature_columns']
        if 'target_column' in st.session_state:
            del st.session_state['target_column']
        
        st.success("✓ Data reset to original")
        st.rerun()
    else:
        st.error("No original data to reset to.")