"""
Communication Skills Assessment - Data Mining Web App
Main Streamlit application
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Add src to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from src.utils import ensure_directories, validate_dataset, get_skill_columns
    from src.data_generation import generate_sample_csv
    from src.cleaning import clean_data
    from src.eda import create_skill_distributions, create_profession_comparison, create_correlation_heatmap, generate_all_plots
    from src.modeling import prepare_features, train_models
    from src.report import generate_report
except ImportError as e:
    st.error(f"Failed to import modules: {str(e)}")
    st.error(f"Please ensure you're running from the communication_skills_web directory")
    st.error(f"Current directory: {os.getcwd()}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Communication Skills Assessment",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'df_raw' not in st.session_state:
    st.session_state.df_raw = None
if 'df_clean' not in st.session_state:
    st.session_state.df_clean = None
if 'removal_stats' not in st.session_state:
    st.session_state.removal_stats = None
if 'model_results' not in st.session_state:
    st.session_state.model_results = None
if 'eda_plots' not in st.session_state:
    st.session_state.eda_plots = []

# Ensure directories exist
ensure_directories()

# Sidebar navigation
st.sidebar.title("📊 Communication Skills Assessment")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["1. Upload / Data", "2. Cleaning", "3. EDA", "4. Modeling", "5. Report / Download"]
)

# ============================================================================
# PAGE 1: Upload / Data
# ============================================================================
if page == "1. Upload / Data":
    st.title("📁 Upload / Data")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload your survey dataset (CSV)",
            type=['csv'],
            help="Upload a CSV file with the required columns"
        )
    
    with col2:
        if st.button("📊 Use Sample Dataset", use_container_width=True):
            try:
                with st.spinner("Generating sample dataset..."):
                    df_sample = generate_sample_csv("data/sample_raw.csv", n=500)
                    st.session_state.df_raw = df_sample
                    st.success("Sample dataset generated successfully!")
                    st.rerun()
            except Exception as e:
                st.error(f"Error generating sample dataset: {str(e)}")
    
    # Load uploaded file
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df_raw = df
            st.success("Dataset loaded successfully!")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
    
    # Display dataset information
    if st.session_state.df_raw is not None:
        df = st.session_state.df_raw
        
        # Validate dataset
        is_valid, error_msg = validate_dataset(df)
        if not is_valid:
            st.error(f"Dataset validation failed: {error_msg}")
        else:
            st.success("✓ Dataset is valid")
        
        st.markdown("### Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        st.markdown("### Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("### Dataset Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Shape:**")
            st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
            
            st.markdown("**Data Types:**")
            st.dataframe(df.dtypes.to_frame('Data Type'), use_container_width=True)
        
        with col2:
            st.markdown("**Missing Values:**")
            missing = df.isnull().sum()
            missing = missing[missing > 0]
            if len(missing) > 0:
                st.dataframe(missing.to_frame('Missing Count'), use_container_width=True)
            else:
                st.info("No missing values found")
            
            st.markdown("**Column Names:**")
            st.write(", ".join(df.columns.tolist()))

# ============================================================================
# PAGE 2: Cleaning
# ============================================================================
elif page == "2. Cleaning":
    st.title("🧹 Data Cleaning")
    st.markdown("---")
    
    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload a dataset first (go to 'Upload / Data' page)")
    else:
        df = st.session_state.df_raw.copy()
        
        st.markdown("### Cleaning Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            handle_missing = st.checkbox("Handle Missing Values", value=True,
                                        help="Fill missing values with median (numeric) or mode (categorical)")
            remove_outliers = st.checkbox("Remove Outliers (IQR method)", value=True,
                                         help="Remove outliers using Interquartile Range method")
            remove_invalid = st.checkbox("Remove Invalid Patterns", value=True,
                                         help="Remove rows where all skill columns are identical and extreme (all 1s or all 5s)")
        
        with col2:
            if remove_outliers:
                outlier_multiplier = st.slider("Outlier IQR Multiplier", 
                                              min_value=0.5, max_value=3.0, 
                                              value=1.5, step=0.1,
                                              help="Multiplier for IQR outlier detection (default: 1.5)")
            else:
                outlier_multiplier = 1.5
        
        if st.button("🔧 Clean Dataset", type="primary", use_container_width=True):
            try:
                with st.spinner("Cleaning dataset..."):
                    df_clean, removal_stats = clean_data(
                        df,
                        handle_missing=handle_missing,
                        remove_outliers=remove_outliers,
                        outlier_multiplier=outlier_multiplier,
                        remove_invalid_patterns=remove_invalid
                    )
                    
                    st.session_state.df_clean = df_clean
                    st.session_state.removal_stats = removal_stats
                    st.success("Dataset cleaned successfully!")
                    st.rerun()
            except Exception as e:
                st.error(f"Error during cleaning: {str(e)}")
        
        # Display cleaning results
        if st.session_state.df_clean is not None:
            st.markdown("### Cleaning Results")
            
            removal_stats = st.session_state.removal_stats
            if removal_stats:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Initial Rows", removal_stats.get('initial_rows', 0))
                with col2:
                    st.metric("Final Rows", removal_stats.get('final_rows', 0))
                with col3:
                    removed = removal_stats.get('initial_rows', 0) - removal_stats.get('final_rows', 0)
                    st.metric("Rows Removed", removed)
                with col4:
                    if removal_stats.get('initial_rows', 0) > 0:
                        pct_removed = (removed / removal_stats.get('initial_rows', 0)) * 100
                        st.metric("% Removed", f"{pct_removed:.1f}%")
                
                st.markdown("**Removal Breakdown:**")
                st.write(f"- Missing values filled: {removal_stats.get('missing_values_filled', 0)}")
                st.write(f"- Inconsistent responses removed: {removal_stats.get('inconsistent_responses_removed', 0)}")
                st.write(f"- Outliers removed: {removal_stats.get('outliers_removed', 0)}")
            
            st.markdown("### Cleaned Dataset Preview")
            st.dataframe(st.session_state.df_clean.head(10), use_container_width=True)
            
            # Download button
            csv = st.session_state.df_clean.to_csv(index=False)
            st.download_button(
                label="📥 Download Cleaned CSV",
                data=csv,
                file_name="cleaned_survey.csv",
                mime="text/csv",
                use_container_width=True
            )

# ============================================================================
# PAGE 3: EDA
# ============================================================================
elif page == "3. EDA":
    st.title("📈 Exploratory Data Analysis")
    st.markdown("---")
    
    # Use cleaned data if available, otherwise raw
    if st.session_state.df_clean is not None:
        df = st.session_state.df_clean.copy()
        st.info("ℹ️ Using cleaned dataset")
    elif st.session_state.df_raw is not None:
        df = st.session_state.df_raw.copy()
        st.warning("⚠️ Using raw dataset (no cleaned data available)")
    else:
        st.warning("⚠️ Please upload a dataset first (go to 'Upload / Data' page)")
        st.stop()
    
    # Add profession column if needed for plots
    if 'profession' not in df.columns and 'profession_encoded' in df.columns:
        # Try to decode profession if mapping exists
        try:
            mapping_path = Path('data/profession_mapping.csv')
            if mapping_path.exists():
                mapping_df = pd.read_csv(mapping_path)
                profession_dict = dict(zip(mapping_df['encoded_value'], mapping_df['profession']))
                df['profession'] = df['profession_encoded'].map(profession_dict)
        except Exception:
            pass
    
    if st.button("📊 Generate EDA Plots", type="primary", use_container_width=True):
        try:
            with st.spinner("Generating plots..."):
                plots = generate_all_plots(df, output_dir='results/plots')
                st.session_state.eda_plots = plots
                st.success(f"Generated {len(plots)} plots successfully!")
                st.rerun()
        except Exception as e:
            st.error(f"Error generating plots: {str(e)}")
    
    # Display plots
    if st.session_state.eda_plots:
        st.markdown("### Generated Plots")
        
        for plot_path in st.session_state.eda_plots:
            if Path(plot_path).exists():
                st.markdown(f"**{Path(plot_path).stem.replace('_', ' ').title()}**")
                st.image(plot_path, use_container_width=True)
                st.markdown("---")
    
    # Show individual plots
    st.markdown("### Interactive Plots")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Skill Distributions"):
            try:
                fig = create_skill_distributions(df)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as e:
                st.error(f"Error: {str(e)}")
        
        if st.button("📊 Correlation Heatmap"):
            try:
                fig = create_correlation_heatmap(df)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    with col2:
        if st.button("📊 Profession Comparison"):
            try:
                fig = create_profession_comparison(df)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as e:
                st.error(f"Error: {str(e)}")

# ============================================================================
# PAGE 4: Modeling
# ============================================================================
elif page == "4. Modeling":
    st.title("🤖 Machine Learning Models")
    st.markdown("---")
    
    # Use cleaned data if available, otherwise raw
    if st.session_state.df_clean is not None:
        df = st.session_state.df_clean.copy()
        st.info("ℹ️ Using cleaned dataset")
    elif st.session_state.df_raw is not None:
        df = st.session_state.df_raw.copy()
        st.warning("⚠️ Using raw dataset (cleaned data recommended)")
    else:
        st.warning("⚠️ Please upload a dataset first (go to 'Upload / Data' page)")
        st.stop()
    
    if st.button("🚀 Train Models", type="primary", use_container_width=True):
        try:
            with st.spinner("Training models..."):
                # Prepare features
                X, y, feature_names = prepare_features(df)
                
                # Train models
                results = train_models(X, y)
                
                st.session_state.model_results = results
                st.success("Models trained successfully!")
                st.rerun()
        except Exception as e:
            st.error(f"Error training models: {str(e)}")
    
    # Display model results
    if st.session_state.model_results:
        results = st.session_state.model_results
        
        st.markdown("### Model Performance")
        
        # Baseline
        st.markdown("#### Baseline (Mean Predictor)")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("RMSE", f"{results['baseline_rmse']:.4f}")
        with col2:
            st.metric("R²", f"{results['baseline_r2']:.4f}")
        
        # Linear Regression
        st.markdown("#### Linear Regression")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Train RMSE", f"{results['lr_train_rmse']:.4f}")
        with col2:
            st.metric("Test RMSE", f"{results['lr_test_rmse']:.4f}")
        with col3:
            st.metric("Train R²", f"{results['lr_train_r2']:.4f}")
        with col4:
            st.metric("Test R²", f"{results['lr_test_r2']:.4f}")
        
        # Check if model is worse than baseline
        if results['lr_test_rmse'] > results['baseline_rmse']:
            st.warning(f"⚠️ Linear Regression RMSE ({results['lr_test_rmse']:.4f}) is worse than baseline ({results['baseline_rmse']:.4f})")
        
        # Random Forest
        st.markdown("#### Random Forest")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Train RMSE", f"{results['rf_train_rmse']:.4f}")
        with col2:
            st.metric("Test RMSE", f"{results['rf_test_rmse']:.4f}")
        with col3:
            st.metric("Train R²", f"{results['rf_train_r2']:.4f}")
        with col4:
            st.metric("Test R²", f"{results['rf_test_r2']:.4f}")
        
        # Check if model is worse than baseline
        if results['rf_test_rmse'] > results['baseline_rmse']:
            st.warning(f"⚠️ Random Forest RMSE ({results['rf_test_rmse']:.4f}) is worse than baseline ({results['baseline_rmse']:.4f})")
        
        # Feature Importance
        st.markdown("#### Feature Importance (Random Forest)")
        rf_imp = results['rf_feature_importance']
        st.dataframe(rf_imp, use_container_width=True)
        
        # Bar chart of feature importance
        fig, ax = plt.subplots(figsize=(10, 6))
        top_features = rf_imp.head(10)
        ax.barh(top_features['feature'], top_features['importance'])
        ax.set_xlabel('Importance')
        ax.set_title('Top 10 Feature Importances (Random Forest)')
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # Predictions table
        st.markdown("#### Predictions Comparison (First 10 Test Samples)")
        pred_df = pd.DataFrame({
            'Actual': results['y_test'].head(10).values,
            'Linear Regression': results['y_test_pred_lr'][:10],
            'Random Forest': results['y_test_pred_rf'][:10]
        })
        st.dataframe(pred_df, use_container_width=True)

# ============================================================================
# PAGE 5: Report / Download
# ============================================================================
elif page == "5. Report / Download":
    st.title("📄 Report / Download")
    st.markdown("---")
    
    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload a dataset first (go to 'Upload / Data' page)")
    else:
        # Generate report
        if st.button("📝 Generate Report", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating report..."):
                    report_content = generate_report(
                        st.session_state.df_raw,
                        st.session_state.df_clean if st.session_state.df_clean is not None else st.session_state.df_raw,
                        st.session_state.removal_stats if st.session_state.removal_stats else {},
                        st.session_state.model_results if st.session_state.model_results else None,
                        st.session_state.eda_plots
                    )
                    
                    st.session_state.report_content = report_content
                    st.success("Report generated successfully!")
            except Exception as e:
                st.error(f"Error generating report: {str(e)}")
        
        # Display and download report
        if 'report_content' in st.session_state:
            st.markdown("### Generated Report")
            st.markdown(st.session_state.report_content)
            
            st.download_button(
                label="📥 Download Report (Markdown)",
                data=st.session_state.report_content,
                file_name="communication_skills_report.md",
                mime="text/markdown",
                use_container_width=True
            )
        
        # Download cleaned CSV
        if st.session_state.df_clean is not None:
            st.markdown("### Download Cleaned Dataset")
            csv = st.session_state.df_clean.to_csv(index=False)
            st.download_button(
                label="📥 Download Cleaned CSV",
                data=csv,
                file_name="cleaned_survey.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("ℹ️ No cleaned dataset available. Please run data cleaning first.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Communication Skills Assessment**")
st.sidebar.markdown("Data Mining Project")

