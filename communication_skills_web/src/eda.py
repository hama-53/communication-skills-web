"""
Exploratory Data Analysis functions for the Communication Skills Assessment web app
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
try:
    from src.utils import get_skill_columns, get_numerical_columns
except ImportError:
    from utils import get_skill_columns, get_numerical_columns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def create_skill_distributions(df, save_path=None):
    """
    Create histograms for skill columns
    
    Args:
        df: DataFrame
        save_path: Optional path to save the plot
    
    Returns:
        matplotlib figure
    """
    skill_columns = get_skill_columns()
    available_skills = [col for col in skill_columns if col in df.columns]
    
    if not available_skills:
        return None
    
    n_skills = len(available_skills)
    n_cols = 3
    n_rows = (n_skills + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_skills == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, skill in enumerate(available_skills):
        ax = axes[idx]
        sns.histplot(data=df, x=skill, bins=5, kde=True, ax=ax, color='steelblue', alpha=0.7)
        ax.set_title(f'Distribution of {skill.replace("_", " ").title()}', fontweight='bold')
        ax.set_xlabel('Rating (1-5)')
        ax.set_ylabel('Frequency')
        ax.set_xticks(range(1, 6))
        
        mean_val = df[skill].mean()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_val:.2f}')
        ax.legend()
    
    # Hide extra subplots
    for idx in range(n_skills, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def create_profession_comparison(df, save_path=None):
    """
    Create boxplot comparing professions by overall score
    
    Args:
        df: DataFrame (must have 'profession' and skill columns)
        save_path: Optional path to save the plot
    
    Returns:
        matplotlib figure
    """
    if 'profession' not in df.columns:
        return None
    
    # Calculate overall score if not present
    skill_columns = get_skill_columns()
    available_skills = [col for col in skill_columns if col in df.columns]
    
    if not available_skills:
        return None
    
    if 'overall_score' not in df.columns:
        df = df.copy()
        df['overall_score'] = df[available_skills].mean(axis=1)
    
    # Get top professions by count
    profession_counts = df['profession'].value_counts()
    top_professions = profession_counts.head(10).index.tolist()
    df_top = df[df['profession'].isin(top_professions)].copy()
    
    if len(df_top) == 0:
        return None
    
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=df_top, x='profession', y='overall_score', ax=ax, palette='Set2')
    plt.xticks(rotation=45, ha='right')
    ax.set_title('Overall Communication Score by Profession (Top 10)', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Profession')
    ax.set_ylabel('Overall Score')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def create_correlation_heatmap(df, save_path=None):
    """
    Create correlation heatmap for numerical features
    
    Args:
        df: DataFrame
        save_path: Optional path to save the plot
    
    Returns:
        matplotlib figure
    """
    numerical_cols = get_numerical_columns()
    available_cols = [col for col in numerical_cols if col in df.columns]
    
    if len(available_cols) < 2:
        return None
    
    corr_data = df[available_cols]
    correlation_matrix = corr_data.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap=cmap,
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, ax=ax)
    
    ax.set_title('Correlation Heatmap of Communication Skills and Demographics',
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def generate_all_plots(df, output_dir='results/plots'):
    """
    Generate all EDA plots and save them
    
    Args:
        df: DataFrame
        output_dir: Directory to save plots
    
    Returns:
        list: List of generated plot file paths
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    generated_plots = []
    
    # Skill distributions
    try:
        fig = create_skill_distributions(df)
        if fig:
            plot_path = f"{output_dir}/skill_distributions.png"
            fig.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            generated_plots.append(plot_path)
    except Exception as e:
        print(f"Error creating skill distributions: {e}")
    
    # Profession comparison
    try:
        fig = create_profession_comparison(df)
        if fig:
            plot_path = f"{output_dir}/profession_comparison.png"
            fig.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            generated_plots.append(plot_path)
    except Exception as e:
        print(f"Error creating profession comparison: {e}")
    
    # Correlation heatmap
    try:
        fig = create_correlation_heatmap(df)
        if fig:
            plot_path = f"{output_dir}/correlation_heatmap.png"
            fig.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            generated_plots.append(plot_path)
    except Exception as e:
        print(f"Error creating correlation heatmap: {e}")
    
    return generated_plots

