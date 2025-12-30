import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# ============================================================================
# DEBUG MODE CONFIGURATION
# ============================================================================
DEBUG_MODE = True  # Set to False to use full dataset

def run_eda():
    """Main function to run exploratory data analysis"""
    
    # Set style for better-looking plots
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    
    # ========================================================================
    # STEP 3: OUTPUT VERIFICATION - Ensure directory exists
    # ========================================================================
    plots_dir = Path('results/plots')
    plots_dir.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Results/plots directory exists: {plots_dir}")
    
    # Load cleaned data
    print("\nLoading cleaned_survey.csv...")
    df = pd.read_csv('data/cleaned_survey.csv')
    
    # ========================================================================
    # STEP 2: SANITY CHECKS - After Loading Data
    # ========================================================================
    print("\n" + "="*60)
    print("SANITY CHECKS - After Loading Data")
    print("="*60)
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    print(f"\nColumn data types:")
    print(df.dtypes)
    
    # ========================================================================
    # DEBUG MODE: Use sample data if enabled
    # ========================================================================
    if DEBUG_MODE:
        print("\n[DEBUG MODE ON] - USING SAMPLE DATA")
        if len(df) > 30:
            df = df.sample(n=30, random_state=42).reset_index(drop=True)
            print(f"Sampled {len(df)} rows for debugging")
    
    # Load profession mapping to decode profession_encoded
    profession_mapping = pd.read_csv('data/profession_mapping.csv')
    profession_dict = dict(zip(profession_mapping['encoded_value'], profession_mapping['profession']))
    df['profession'] = df['profession_encoded'].map(profession_dict)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}\n")
    
    # Define skill columns
    skill_columns = ['verbal_skill', 'listening_skill', 'presentation_skill', 
                     'confidence', 'team_communication']
    
    # Track generated plot files
    generated_plots = []
    
    # ============================================================================
    # 1. SKILL DISTRIBUTION PLOTS
    # ============================================================================
    print("\n" + "="*60)
    print("Creating skill distribution plots...")
    print("="*60)
    
    # Create a figure with subplots for each skill
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, skill in enumerate(skill_columns):
        ax = axes[idx]
        
        # Create histogram with KDE
        sns.histplot(data=df, x=skill, bins=5, kde=True, ax=ax, color='steelblue', alpha=0.7)
        ax.set_title(f'Distribution of {skill.replace("_", " ").title()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Rating (1-5)', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_xticks(range(1, 6))
        
        # Add mean line
        mean_val = df[skill].mean()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.legend()
        
        # Add statistics text
        stats_text = f'Mean: {mean_val:.2f}\nStd: {df[skill].std():.2f}\nMedian: {df[skill].median():.0f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Remove the last empty subplot
    fig.delaxes(axes[5])
    
    plt.suptitle('Distribution of Communication Skills', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plot_path = 'results/plots/skill_distributions.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Verify plot was created
    if os.path.exists(plot_path):
        generated_plots.append(plot_path)
        print(f"  [OK] Saved: {plot_path}")
    else:
        raise Exception(f"ERROR: Plot file {plot_path} was not created!")
    
    # ============================================================================
    # 2. BOXPLOTS COMPARING PROFESSIONS
    # ============================================================================
    print("\n" + "="*60)
    print("Creating boxplots comparing professions...")
    print("="*60)
    
    # Get top professions by count for better visualization
    profession_counts = df['profession'].value_counts()
    top_professions = profession_counts.head(10).index.tolist()  # Top 10 professions
    
    # Filter data for top professions
    df_top_prof = df[df['profession'].isin(top_professions)].copy()
    
    # Create boxplots for each skill by profession
    for skill in skill_columns:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create boxplot
        box_plot = sns.boxplot(data=df_top_prof, x='profession', y=skill, ax=ax, 
                              hue='profession', palette='Set2', legend=False)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        
        ax.set_title(f'{skill.replace("_", " ").title()} by Profession', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Profession', fontsize=12)
        ax.set_ylabel('Rating (1-5)', fontsize=12)
        ax.set_ylim(0.5, 5.5)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = f'results/plots/boxplot_{skill}_by_profession.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Verify plot was created
        if os.path.exists(filename):
            generated_plots.append(filename)
            print(f"  [OK] Saved: {filename}")
        else:
            raise Exception(f"ERROR: Plot file {filename} was not created!")
    
    # Create a combined boxplot showing all skills for top professions
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Prepare data for grouped boxplot
    df_melted = df_top_prof.melt(
        id_vars=['profession'],
        value_vars=skill_columns,
        var_name='skill',
        value_name='rating'
    )
    
    # Create grouped boxplot
    sns.boxplot(data=df_melted, x='profession', y='rating', hue='skill', ax=ax, palette='Set2')
    plt.xticks(rotation=45, ha='right')
    ax.set_title('All Communication Skills by Profession (Top 10)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Profession', fontsize=12)
    ax.set_ylabel('Rating (1-5)', fontsize=12)
    ax.legend(title='Skill', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'results/plots/boxplot_all_skills_by_profession.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Verify plot was created
    if os.path.exists(plot_path):
        generated_plots.append(plot_path)
        print(f"  [OK] Saved: {plot_path}")
    else:
        raise Exception(f"ERROR: Plot file {plot_path} was not created!")
    
    # ============================================================================
    # 3. CORRELATION HEATMAP
    # ============================================================================
    print("\n" + "="*60)
    print("Creating correlation heatmap...")
    print("="*60)
    
    # Select numerical columns for correlation
    numerical_cols = ['age', 'years_experience'] + skill_columns
    corr_data = df[numerical_cols]
    
    # Calculate correlation matrix
    correlation_matrix = corr_data.corr()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create custom colormap
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    
    # Plot heatmap with annotations
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap=cmap, 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, ax=ax)
    
    ax.set_title('Correlation Heatmap of Communication Skills and Demographics', 
                 fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plot_path = 'results/plots/correlation_heatmap.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Verify plot was created
    if os.path.exists(plot_path):
        generated_plots.append(plot_path)
        print(f"  [OK] Saved: {plot_path}")
    else:
        raise Exception(f"ERROR: Plot file {plot_path} was not created!")
    
    # ============================================================================
    # ADDITIONAL ANALYSIS: Skill Summary Statistics
    # ============================================================================
    print("\n" + "="*60)
    print("Generating summary statistics...")
    print("="*60)
    
    # Create summary statistics table
    summary_stats = df[skill_columns].describe().T
    summary_stats['median'] = df[skill_columns].median()
    summary_stats = summary_stats[['mean', 'median', 'std', 'min', 'max']]
    
    print("\nSkill Summary Statistics:")
    print(summary_stats)
    
    # Save summary statistics
    summary_stats.to_csv('results/skill_summary_statistics.csv')
    print("\n  [OK] Saved: results/skill_summary_statistics.csv")
    
    # ============================================================================
    # ADDITIONAL VISUALIZATION: Average Skills by Profession
    # ============================================================================
    print("\n" + "="*60)
    print("Creating average skills by profession visualization...")
    print("="*60)
    
    # Calculate mean skills by profession
    prof_skill_means = df.groupby('profession')[skill_columns].mean()
    
    # Sort by overall average skill
    prof_skill_means['overall_avg'] = prof_skill_means.mean(axis=1)
    prof_skill_means = prof_skill_means.sort_values('overall_avg', ascending=False)
    
    # Create heatmap of average skills by profession
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(prof_skill_means[skill_columns], annot=True, fmt='.2f', 
                cmap='YlOrRd', linewidths=0.5, ax=ax, cbar_kws={'label': 'Average Rating'})
    
    ax.set_title('Average Communication Skills by Profession', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Communication Skill', fontsize=12)
    ax.set_ylabel('Profession', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plot_path = 'results/plots/heatmap_avg_skills_by_profession.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Verify plot was created
    if os.path.exists(plot_path):
        generated_plots.append(plot_path)
        print(f"  [OK] Saved: {plot_path}")
    else:
        raise Exception(f"ERROR: Plot file {plot_path} was not created!")
    
    # ========================================================================
    # STEP 3: OUTPUT VERIFICATION - List all generated plots
    # ========================================================================
    print("\n" + "="*60)
    print("OUTPUT VERIFICATION - Generated Plots")
    print("="*60)
    print(f"Total plots generated: {len(generated_plots)}")
    for plot_file in generated_plots:
        if os.path.exists(plot_file):
            file_size_kb = os.path.getsize(plot_file) / 1024
            print(f"  [OK] {plot_file} ({file_size_kb:.2f} KB)")
        else:
            print(f"  [ERROR] {plot_file} (MISSING!)")
    
    print("\n" + "="*60)
    print("Exploratory Data Analysis Complete!")
    print("="*60)
    print(f"\nAll plots saved to: results/plots/")
    print(f"Summary statistics saved to: results/skill_summary_statistics.csv")
    
    print("\n[SUCCESS] eda.py finished successfully")
    
    return generated_plots

if __name__ == "__main__":
    run_eda()
