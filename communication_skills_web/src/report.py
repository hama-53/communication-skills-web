"""
Report generation functions for the Communication Skills Assessment web app
"""
import pandas as pd
from datetime import datetime
try:
    from src.utils import get_skill_columns
except ImportError:
    from utils import get_skill_columns

def generate_report(df_raw, df_clean, removal_stats, model_results, eda_plots):
    """
    Generate a markdown report summarizing the analysis
    
    Args:
        df_raw: Original raw DataFrame
        df_clean: Cleaned DataFrame
        removal_stats: Dictionary with removal statistics
        model_results: Dictionary with model results
        eda_plots: List of generated plot file paths
    
    Returns:
        str: Markdown report content
    """
    report = []
    report.append("# Communication Skills Assessment - Data Mining Report")
    report.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Dataset Information
    report.append("## 1. Dataset Information\n")
    report.append(f"- **Initial dataset size:** {removal_stats.get('initial_rows', len(df_raw))} rows")
    report.append(f"- **Final dataset size:** {removal_stats.get('final_rows', len(df_clean))} rows")
    report.append(f"- **Columns:** {len(df_clean.columns)}")
    
    # Cleaning Summary
    report.append("\n## 2. Data Cleaning Summary\n")
    report.append("### Rows Removed:")
    report.append(f"- **Missing values filled:** {removal_stats.get('missing_values_filled', 0)}")
    report.append(f"- **Inconsistent responses removed:** {removal_stats.get('inconsistent_responses_removed', 0)}")
    report.append(f"- **Outliers removed:** {removal_stats.get('outliers_removed', 0)}")
    report.append(f"- **Total rows removed:** {removal_stats.get('initial_rows', 0) - removal_stats.get('final_rows', 0)}")
    
    # EDA Summary
    report.append("\n## 3. Exploratory Data Analysis Summary\n")
    skill_columns = get_skill_columns()
    available_skills = [col for col in skill_columns if col in df_clean.columns]
    
    if available_skills:
        report.append("### Skill Statistics:")
        for skill in available_skills:
            mean_val = df_clean[skill].mean()
            std_val = df_clean[skill].std()
            report.append(f"- **{skill.replace('_', ' ').title()}:** Mean = {mean_val:.2f}, Std = {std_val:.2f}")
        
        # Overall score
        if 'overall_score' not in df_clean.columns:
            df_clean_temp = df_clean.copy()
            df_clean_temp['overall_score'] = df_clean_temp[available_skills].mean(axis=1)
        else:
            df_clean_temp = df_clean
        
        overall_mean = df_clean_temp['overall_score'].mean()
        overall_std = df_clean_temp['overall_score'].std()
        report.append(f"\n- **Overall Score:** Mean = {overall_mean:.2f}, Std = {overall_std:.2f}")
    
    # Profession analysis
    if 'profession' in df_clean.columns:
        profession_counts = df_clean['profession'].value_counts()
        report.append(f"\n### Profession Distribution:")
        report.append(f"- **Number of unique professions:** {df_clean['profession'].nunique()}")
        report.append(f"- **Top 3 professions:** {', '.join(profession_counts.head(3).index.tolist())}")
    
    # Correlation insights
    if len(available_skills) >= 2:
        correlations = df_clean[available_skills].corr()
        # Get average correlation between skills
        mask = np.triu(np.ones_like(correlations, dtype=bool), k=1)
        avg_corr = correlations.where(mask).stack().mean()
        report.append(f"\n### Correlation Analysis:")
        report.append(f"- **Average correlation between skills:** {avg_corr:.3f}")
    
    report.append(f"\n### Generated Plots: {len(eda_plots)}")
    for plot in eda_plots:
        report.append(f"- {plot}")
    
    # Model Results
    report.append("\n## 4. Machine Learning Model Results\n")
    
    if model_results:
        report.append("### Baseline Performance:")
        report.append(f"- **RMSE:** {model_results.get('baseline_rmse', 0):.4f}")
        report.append(f"- **R²:** {model_results.get('baseline_r2', 0):.4f}")
        
        report.append("\n### Linear Regression:")
        report.append(f"- **Training RMSE:** {model_results.get('lr_train_rmse', 0):.4f}")
        report.append(f"- **Test RMSE:** {model_results.get('lr_test_rmse', 0):.4f}")
        report.append(f"- **Training R²:** {model_results.get('lr_train_r2', 0):.4f}")
        report.append(f"- **Test R²:** {model_results.get('lr_test_r2', 0):.4f}")
        
        report.append("\n### Random Forest:")
        report.append(f"- **Training RMSE:** {model_results.get('rf_train_rmse', 0):.4f}")
        report.append(f"- **Test RMSE:** {model_results.get('rf_test_rmse', 0):.4f}")
        report.append(f"- **Training R²:** {model_results.get('rf_train_r2', 0):.4f}")
        report.append(f"- **Test R²:** {model_results.get('rf_test_r2', 0):.4f}")
        
        # Feature importance
        if 'rf_feature_importance' in model_results:
            rf_imp = model_results['rf_feature_importance']
            report.append("\n### Top 5 Most Important Features (Random Forest):")
            for idx, row in rf_imp.head(5).iterrows():
                report.append(f"- **{row['feature']}:** {row['importance']:.4f}")
        
        # Model comparison
        lr_better = model_results.get('lr_test_rmse', float('inf')) < model_results.get('rf_test_rmse', float('inf'))
        best_model = "Linear Regression" if lr_better else "Random Forest"
        report.append(f"\n### Best Model: {best_model}")
    
    report.append("\n---\n")
    report.append("*Report generated by Communication Skills Assessment - Data Mining Web App*")
    
    return "\n".join(report)

