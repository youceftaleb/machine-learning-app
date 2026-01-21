import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
import matplotlib.pyplot as plt


def drop_columns(df):
    """Drop unnecessary columns"""
    st.subheader("1. Drop Unnecessary Columns")
    columns_to_drop = st.multiselect(
        "Select columns to drop:",
        options=df.columns.tolist(),
        key="drop_cols"
    )

    if columns_to_drop:
        if st.button("Apply Drop Columns"):
            st.session_state['df_processed'] = st.session_state['df_processed'].drop(columns=columns_to_drop)
            st.success(f"✓ Dropped {len(columns_to_drop)} column(s)")
            st.rerun()

def handle_missing_values(df):
    """Handle missing values in the dataset"""
    st.subheader("2. Handle Missing Values")
    
    missing_cols = df.columns[df.isnull().any()].tolist()
    
    if missing_cols:
        st.write(f"Columns with missing values: {missing_cols}")
        
        # Create tabs for different approaches
        tab1, tab2, tab3, tab4 = st.tabs([
            "Basic Strategies", 
            "Explore Patterns", 
            "Custom Fill", 
            "Manual Editing"
        ])
        
        # TAB 1: Basic Strategies - IMPROVED VERSION
        with tab1:
            st.write("**Quick filling strategies:**")
            
            # Add option to apply to all or specific columns
            apply_scope = st.radio(
                "Apply to:",
                ["All columns with missing values", "Specific column"],
                key="apply_scope"
            )
            
            if apply_scope == "Specific column":
                selected_col = st.selectbox(
                    "Select column:",
                    options=missing_cols,
                    key="selected_missing_col"
                )
                
                # Show column info
                missing_count = df[selected_col].isnull().sum()
                col_type = "Numeric" if pd.api.types.is_numeric_dtype(df[selected_col]) else "Categorical"
                st.info(f"ℹ️ Column '{selected_col}' has {missing_count} missing values ({col_type})")
                
                # Filter strategies based on column type
                if pd.api.types.is_numeric_dtype(df[selected_col]):
                    strategy_options = ["None", "Fill with Mean", "Fill with Median", "Fill with Mode", "Drop rows with missing values"]
                else:
                    strategy_options = ["None", "Fill with Mode", "Drop rows with missing values"]
                
                missing_strategy = st.selectbox(
                    "Choose strategy:",
                    strategy_options,
                    key="missing_strategy_single"
                )

                if missing_strategy != "None" and missing_strategy != "Drop rows with missing values":
                    # Calculate preview value
                    if missing_strategy == "Fill with Mean":
                        preview_value = df[selected_col].mean()
                        st.info(f"📊 Will fill with mean: {preview_value:.2f}")
                    elif missing_strategy == "Fill with Median":
                        preview_value = df[selected_col].median()
                        st.info(f"📊 Will fill with median: {preview_value:.2f}")
                    elif missing_strategy == "Fill with Mode":
                        mode_values = df[selected_col].mode()
                        if len(mode_values) > 0:
                            preview_value = mode_values[0]
                            st.info(f"📊 Will fill with mode: {preview_value}")


                if missing_strategy != "None":
                    if st.button("Apply to Selected Column", key="apply_single"):
                        if missing_strategy == "Fill with Mean":
                            fill_value = st.session_state['df_processed'][selected_col].mean()
                            st.session_state['df_processed'][selected_col] = st.session_state['df_processed'][selected_col].fillna(fill_value)
                            st.success(f"✓ Filled {missing_count} missing values in '{selected_col}' with mean ({fill_value:.2f})")
                            st.rerun()
                            
                        elif missing_strategy == "Fill with Median":
                            fill_value = st.session_state['df_processed'][selected_col].median()
                            st.session_state['df_processed'][selected_col] = st.session_state['df_processed'][selected_col].fillna(fill_value)
                            st.success(f"✓ Filled {missing_count} missing values in '{selected_col}' with median ({fill_value:.2f})")
                            st.rerun()
                            
                        elif missing_strategy == "Fill with Mode":
                            mode_values = st.session_state['df_processed'][selected_col].mode()
                            if len(mode_values) > 0:
                                fill_value = mode_values[0]
                                st.session_state['df_processed'][selected_col] = st.session_state['df_processed'][selected_col].fillna(fill_value)
                                st.success(f"✓ Filled {missing_count} missing values in '{selected_col}' with mode ('{fill_value}')")
                                st.rerun()
                            else:
                                st.error("Cannot calculate mode for this column")
                            
                        elif missing_strategy == "Drop rows with missing values":
                            before_rows = len(st.session_state['df_processed'])
                            st.session_state['df_processed'] = st.session_state['df_processed'].dropna(subset=[selected_col])
                            dropped = before_rows - len(st.session_state['df_processed'])
                            st.success(f"✓ Dropped {dropped} rows with missing values in '{selected_col}'")
                            st.rerun()
            
            else:  # Apply to all columns
                missing_strategy = st.selectbox(
                    "Choose strategy:",
                    ["None", "Fill with Mean", "Fill with Median", "Fill with Mode", "Drop rows with missing values"],
                    key="missing_strategy_all"
                )
                
                if missing_strategy != "None":
                    if st.button("Apply to All Columns", key="apply_all"):
                        if missing_strategy == "Fill with Mean":
                            numeric_cols = df.select_dtypes(include=[np.number]).columns
                            filled_count = 0
                            for col in numeric_cols:
                                if df[col].isnull().any():
                                    count = df[col].isnull().sum()
                                    st.session_state['df_processed'][col] = st.session_state['df_processed'][col].fillna(st.session_state['df_processed'][col].mean())
                                    filled_count += count
                            st.success(f"✓ Filled {filled_count} missing values across numeric columns with mean")
                            st.rerun()
                            
                        elif missing_strategy == "Fill with Median":
                            numeric_cols = df.select_dtypes(include=[np.number]).columns
                            filled_count = 0
                            for col in numeric_cols:
                                if df[col].isnull().any():
                                    count = df[col].isnull().sum()
                                    st.session_state['df_processed'][col] = st.session_state['df_processed'][col].fillna(st.session_state['df_processed'][col].median())
                                    filled_count += count
                            st.success(f"✓ Filled {filled_count} missing values across numeric columns with median")
                            st.rerun()
                            
                        elif missing_strategy == "Fill with Mode":
                            filled_count = 0
                            for col in df.columns:
                                if df[col].isnull().any():
                                    mode_values = st.session_state['df_processed'][col].mode()
                                    if len(mode_values) > 0:
                                        count = df[col].isnull().sum()
                                        st.session_state['df_processed'][col] = st.session_state['df_processed'][col].fillna(mode_values[0])
                                        filled_count += count
                            st.success(f"✓ Filled {filled_count} missing values across all columns with mode")
                            st.rerun()
                            
                        elif missing_strategy == "Drop rows with missing values":
                            before_rows = len(st.session_state['df_processed'])
                            st.session_state['df_processed'] = st.session_state['df_processed'].dropna()
                            st.success(f"✓ Dropped {before_rows - len(st.session_state['df_processed'])} rows with any missing values")
                            st.rerun()

        # TAB 2: Explore Patterns (NEW)
        with tab2:
            st.write("**Explore data patterns to make informed decisions:**")
            st.info("ℹ️ Use this to understand your data before deciding how to fill missing values")
            
            col1, col2 = st.columns(2)
            
            with col1:
                analyze_col = st.selectbox(
                    "Column to analyze:",
                    options=df.columns.tolist(),
                    key="analyze_col"
                )
            
            with col2:
                groupby_col = st.selectbox(
                    "Group by:",
                    options=[col for col in df.columns.tolist() if col != analyze_col],
                    key="groupby_col"
                )
            
            if st.button("Show Grouped Statistics", key="show_grouped"):
                st.write(f"**Statistics for '{analyze_col}' grouped by '{groupby_col}':**")
                
                # Check if column is numeric or categorical
                if pd.api.types.is_numeric_dtype(df[analyze_col]):
                    # Numeric column - show mean, median, min, max, count
                    grouped_stats = df.groupby(groupby_col)[analyze_col].agg([
                        ('Count', 'count'),
                        ('Missing', lambda x: x.isnull().sum()),
                        ('Mean', 'mean'),
                        ('Median', 'median'),
                        ('Std Dev', 'std'),
                        ('Min', 'min'),
                        ('Max', 'max')
                    ]).round(2)
                    
                    st.dataframe(grouped_stats, width='stretch')
                    
                    # Visualization
                    st.write("**Visual representation:**")
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                    
                    # Box plot
                    df.boxplot(column=analyze_col, by=groupby_col, ax=ax1)
                    ax1.set_title(f'{analyze_col} by {groupby_col}')
                    ax1.set_xlabel(groupby_col)
                    ax1.set_ylabel(analyze_col)
                    plt.sca(ax1)
                    plt.xticks(rotation=45, ha='right')
                    
                    # Mean comparison
                    means = df.groupby(groupby_col)[analyze_col].mean()
                    ax2.bar(range(len(means)), means.values)
                    ax2.set_xticks(range(len(means)))
                    ax2.set_xticklabels(means.index, rotation=45, ha='right')
                    ax2.set_title(f'Mean {analyze_col} by {groupby_col}')
                    ax2.set_xlabel(groupby_col)
                    ax2.set_ylabel(f'Mean {analyze_col}')
                    ax2.grid(axis='y', alpha=0.3)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                    
                else:
                    # Categorical column - show value counts
                    grouped_stats = df.groupby(groupby_col)[analyze_col].agg([
                        ('Count', 'count'),
                        ('Missing', lambda x: x.isnull().sum()),
                        ('Unique Values', 'nunique'),
                        ('Most Common', lambda x: x.mode()[0] if len(x.mode()) > 0 else None)
                    ])
                    
                    st.dataframe(grouped_stats, width='stretch')
                    
                    # Show value distribution for each group
                    st.write("**Value distribution per group:**")
                    for group_name in df[groupby_col].unique():
                        if pd.notna(group_name):
                            st.write(f"**{groupby_col} = {group_name}:**")
                            value_counts = df[df[groupby_col] == group_name][analyze_col].value_counts()
                            st.write(value_counts.head(10))
                            st.write("---")
        
        # TAB 3: Custom Fill (NEW)
        with tab3:
            st.write("**Fill missing values with custom values:**")
            
            custom_fill_col = st.selectbox(
                "Select column to fill:",
                options=missing_cols,
                key="custom_fill_col"
            )
            
            col_type = df[custom_fill_col].dtype
            
            # Determine input type based on column type
            if pd.api.types.is_numeric_dtype(df[custom_fill_col]):
                custom_value = st.number_input(
                    "Enter value to fill missing entries:",
                    value=0.0,
                    key="custom_numeric_value"
                )
            else:
                custom_value = st.text_input(
                    "Enter value to fill missing entries:",
                    value="Unknown",
                    key="custom_text_value"
                )
            
            # Preview
            missing_count = df[custom_fill_col].isnull().sum()
            st.info(f"ℹ️ This will fill {missing_count} missing values in '{custom_fill_col}' with '{custom_value}'")
            
            if st.button("Apply Custom Fill", key="apply_custom_fill"):
                st.session_state['df_processed'][custom_fill_col] = st.session_state['df_processed'][custom_fill_col].fillna(custom_value)
                st.success(f"✓ Filled {missing_count} missing values in '{custom_fill_col}' with '{custom_value}'")
                st.rerun()
        
        # TAB 4: Manual Editing (NEW)
        with tab4:
            st.write("**Manually edit or search-replace values:**")

            edit_mode = st.radio(
                "Choose editing mode:",
                ["View & Filter Rows", "Search & Replace"],
                key="edit_mode"
            )
            
            if edit_mode == "View & Filter Rows":
                st.write("**View rows with missing values:**")
                
                filter_col = st.selectbox(
                    "Show rows with missing values in:",
                    options=missing_cols,
                    key="filter_col"
                )
                
                # Get rows with missing values in selected column
                missing_rows = df[df[filter_col].isnull()]
                
                st.write(f"Found {len(missing_rows)} rows with missing values in '{filter_col}':")
                
                if len(missing_rows) > 0:
                    # Show editable dataframe
                    st.write("**Note:** Due to Streamlit limitations, use Search & Replace for bulk edits, or edit your CSV externally for complex changes.")
                    
                    # Display with row indices
                    display_df = missing_rows.copy()
                    display_df.insert(0, 'Row Index', missing_rows.index)
                    st.dataframe(display_df, width='stretch')
                    
                    st.info("💡 Tip: Note the row indices and use Search & Replace to update specific values.")
                else:
                    st.success(f"No missing values in '{filter_col}'")
            
            else:  # Search & Replace
                st.write("**Search and replace values:**")
                st.info("💡 Use this to replace zeros, fix typos, or standardize values - works whether you have missing values or not!")

                replace_col = st.selectbox(
                    "Select column:",
                    options=df.columns.tolist(),
                    key="replace_col"
                )
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # For search, allow NaN as an option
                    search_for_nan = st.checkbox("Search for missing values (NaN)", key="search_nan")
                    
                    if not search_for_nan:
                        if pd.api.types.is_numeric_dtype(df[replace_col]):
                            search_value = st.number_input("Find value:", value=0.0, key="search_num")
                        else:
                            search_value = st.text_input("Find value:", value="", key="search_text")
                    else:
                        search_value = None
                
                with col2:
                    if pd.api.types.is_numeric_dtype(df[replace_col]):
                        replace_value = st.number_input("Replace with:", value=0.0, key="replace_num")
                    else:
                        replace_value = st.text_input("Replace with:", value="", key="replace_text")
                
                # Preview how many rows will be affected
                if search_for_nan:
                    affected_count = df[replace_col].isnull().sum()
                    preview_text = f"Will replace {affected_count} missing values"
                else:
                    affected_count = (df[replace_col] == search_value).sum()
                    preview_text = f"Will replace {affected_count} instances of '{search_value}'"
                
                st.info(f"ℹ️ {preview_text} in '{replace_col}' with '{replace_value}'")
                
                if affected_count > 0:
                    # Show preview of affected rows
                    if search_for_nan:
                        preview_rows = df[df[replace_col].isnull()].head(5)
                    else:
                        preview_rows = df[df[replace_col] == search_value].head(5)
                    
                    st.write("**Preview of affected rows (first 5):**")
                    st.dataframe(preview_rows, width='stretch')
                    
                    if st.button("Apply Search & Replace", key="apply_replace"):
                        if search_for_nan:
                            st.session_state['df_processed'][replace_col] = st.session_state['df_processed'][replace_col].fillna(replace_value)
                        else:
                            st.session_state['df_processed'][replace_col] = st.session_state['df_processed'][replace_col].replace(search_value, replace_value)
                        
                        st.success(f"✓ Replaced {affected_count} values in '{replace_col}'")
                        st.rerun()
                else:
                    st.warning("No matching values found to replace.")
    
    else:
        # NO MISSING VALUES - Show only Search & Replace
        st.info("No missing values found!")
        
        st.subheader("Search & Replace Values")
        st.write("**Search and replace any values in your dataset:**")
        st.info("💡 Use this to replace zeros, fix typos, standardize values, or clean your data!")
        
        replace_col = st.selectbox(
            "Select column:",
            options=df.columns.tolist(),
            key="replace_col_no_missing"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            if pd.api.types.is_numeric_dtype(df[replace_col]):
                search_value = st.number_input("Find value:", value=0.0, key="search_num_no_missing")
            else:
                search_value = st.text_input("Find value:", value="", key="search_text_no_missing")
        
        with col2:
            if pd.api.types.is_numeric_dtype(df[replace_col]):
                replace_value = st.number_input("Replace with:", value=0.0, key="replace_num_no_missing")
            else:
                replace_value = st.text_input("Replace with:", value="", key="replace_text_no_missing")
        
        # Preview how many rows will be affected
        affected_count = (df[replace_col] == search_value).sum()
        st.info(f"ℹ️ Will replace {affected_count} instances of '{search_value}' in '{replace_col}' with '{replace_value}'")
        
        if affected_count > 0:
            # Show preview of affected rows
            preview_rows = df[df[replace_col] == search_value].head(5)
            
            st.write("**Preview of affected rows (first 5):**")
            st.dataframe(preview_rows, use_container_width=True)
            
            if st.button("Apply Search & Replace", key="apply_replace_no_missing"):
                st.session_state['df_processed'][replace_col] = st.session_state['df_processed'][replace_col].replace(search_value, replace_value)
                st.success(f"✓ Replaced {affected_count} values in '{replace_col}'")
                st.rerun()
        else:
            st.warning("No matching values found to replace.")



def handle_outliers(df):
    """Handle outliers using IQR method"""
    st.subheader("3. Handle Outliers")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        outlier_col = st.selectbox("Select column to check for outliers:", numeric_cols, key="outlier_col")
        
        if outlier_col:
            # Show box plot
            fig, ax = plt.subplots()
            df.boxplot(column=outlier_col, ax=ax)
            st.pyplot(fig)
            plt.close()
            
            outlier_method = st.radio(
                "Choose outlier handling method:",
                ["None", "Remove outliers (IQR method)", "Cap outliers (IQR method)"],
                key="outlier_method"
            )
            
            if outlier_method != "None" and st.button("Apply Outlier Handling"):
                Q1 = df[outlier_col].quantile(0.25)
                Q3 = df[outlier_col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                if outlier_method == "Remove outliers (IQR method)":
                    before_rows = len(st.session_state['df_processed'])
                    st.session_state['df_processed'] = st.session_state['df_processed'][
                        (st.session_state['df_processed'][outlier_col] >= lower_bound) & 
                        (st.session_state['df_processed'][outlier_col] <= upper_bound)
                    ]
                    st.success(f"✓ Removed {before_rows - len(st.session_state['df_processed'])} outlier rows")
                    st.rerun()
                    
                elif outlier_method == "Cap outliers (IQR method)":
                    st.session_state['df_processed'][outlier_col] = st.session_state['df_processed'][outlier_col].clip(lower_bound, upper_bound)
                    st.success(f"✓ Capped outliers in {outlier_col}")
                    st.rerun()

def encode_categorical(df):
    """Encode categorical variables"""
    st.subheader("5. Encode Categorical Variables")
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if categorical_cols:
        st.write(f"Categorical columns found: {categorical_cols}")
        
        cols_to_encode = st.multiselect(
            "Select columns to encode:",
            options=categorical_cols,
            key="encode_cols"
        )
        
        if cols_to_encode:
            encoding_method = st.radio(
                "Choose encoding method:",
                ["Label Encoding (Automatic)", "Ordinal Encoding (Custom Order)", "One-Hot Encoding"],
                key="encoding_method"
            )
            
            if encoding_method == "Label Encoding (Automatic)":
                if st.button("Apply Label Encoding"):
                    for col in cols_to_encode:
                        le = LabelEncoder()
                        st.session_state['df_processed'][col] = le.fit_transform(st.session_state['df_processed'][col].astype(str))
                        
                        # Show the mapping
                        unique_values = df[col].unique()
                        encoded_values = le.transform(unique_values.astype(str))
                        mapping = dict(zip(unique_values, encoded_values))
                        st.write(f"Encoding for '{col}': {mapping}")
                    
                    st.success(f"✓ Label encoded {len(cols_to_encode)} column(s)")
                    st.rerun()
            
            elif encoding_method == "Ordinal Encoding (Custom Order)":
                st.info("Define the order for each column (from lowest to highest)")
                
                # Store custom orders for each column
                custom_orders = {}
                
                for col in cols_to_encode:
                    st.write(f"**Column: {col}**")
                    unique_vals = df[col].unique().tolist()
                    st.write(f"Unique values: {unique_vals}")
                    
                    # Let user define order
                    st.write("Drag to reorder (or manually specify order below):")
                    
                    # Text area for custom order
                    order_input = st.text_area(
                        f"Enter values in order for '{col}' (one per line, from lowest to highest):",
                        value='\n'.join(str(v) for v in unique_vals),
                        key=f"order_{col}",
                        height=150
                    )
                    
                    custom_order = [v.strip() for v in order_input.split('\n') if v.strip()]
                    custom_orders[col] = custom_order
                    
                    # Preview the mapping
                    preview_mapping = {val: idx for idx, val in enumerate(custom_order)}
                    st.write(f"Preview mapping: {preview_mapping}")
                    st.write("---")
                
                if st.button("Apply Ordinal Encoding"):
                    for col in cols_to_encode:
                        if col in custom_orders:
                            # Create mapping dictionary
                            order_map = {val: idx for idx, val in enumerate(custom_orders[col])}
                            
                            # Apply mapping
                            st.session_state['df_processed'][col] = st.session_state['df_processed'][col].map(order_map)
                            
                            st.write(f"Applied ordinal encoding for '{col}': {order_map}")
                    
                    st.success(f"✓ Ordinal encoded {len(cols_to_encode)} column(s)")
                    st.rerun()
                    
            elif encoding_method == "One-Hot Encoding":
                drop_first = st.checkbox(
                    "Drop first category (recommended to avoid multicollinearity)",
                    value=True,
                    key="drop_first",
                    help="When checked, creates n-1 columns for n categories."
                )
                
                st.info(
                    "**Note:** If you have 3 categories and drop first is enabled, "
                    "only 2 new columns will be created."
                )
                
                if st.button("Apply One-Hot Encoding"):
                    st.session_state['df_processed'] = pd.get_dummies(
                        st.session_state['df_processed'], 
                        columns=cols_to_encode, 
                        drop_first=drop_first
                    )
                    
                    if drop_first:
                        st.success(f"✓ One-hot encoded {len(cols_to_encode)} column(s) (with first category dropped)")
                    else:
                        st.success(f"✓ One-hot encoded {len(cols_to_encode)} column(s) (all categories included)")
                    st.rerun()
    else:
        st.info("No categorical columns found!")

def scale_features(df):
    """Scale numerical features"""
    st.subheader("6. Feature Scaling")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        scaling_method = st.selectbox(
            "Choose scaling method:",
            ["None", "Standardization (StandardScaler)", "Normalization (MinMaxScaler)"],
            key="scaling_method"
        )
        
        if scaling_method != "None":
            cols_to_scale = st.multiselect(
                "Select columns to scale:",
                options=numeric_cols,
                default=numeric_cols,
                key="scale_cols"
            )
            
            # MinMaxScaler range selection
            if scaling_method == "Normalization (MinMaxScaler)":
                col1, col2 = st.columns(2)
                with col1:
                    min_val = st.number_input("Minimum value:", value=0.0, key="min_val")
                with col2:
                    max_val = st.number_input("Maximum value:", value=1.0, key="max_val")
            
            if cols_to_scale and st.button("Apply Scaling"):
                if scaling_method == "Standardization (StandardScaler)":
                    scaler = StandardScaler()
                    st.session_state['df_processed'][cols_to_scale] = scaler.fit_transform(st.session_state['df_processed'][cols_to_scale])
                    st.success("✓ Applied standardization")
                    st.rerun()
                    
                elif scaling_method == "Normalization (MinMaxScaler)":
                    scaler = MinMaxScaler(feature_range=(min_val, max_val))
                    st.session_state['df_processed'][cols_to_scale] = scaler.fit_transform(st.session_state['df_processed'][cols_to_scale])
                    st.success(f"✓ Applied normalization (range: {min_val} to {max_val})")
                    st.rerun()