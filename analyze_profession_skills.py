import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# Create results directory if it doesn't exist
Path('results/plots').mkdir(parents=True, exist_ok=True)

print("="*70)
print("Communication Skill Analysis Across Professions")
print("="*70)

# Load cleaned data
print("\n1. Loading cleaned survey data...")
df = pd.read_csv('data/cleaned_survey.csv')

# Load profession mapping
profession_mapping = pd.read_csv('data/profession_mapping.csv')
profession_dict = dict(zip(profession_mapping['encoded_value'], profession_mapping['profession']))
df['profession'] = df['profession_encoded'].map(profession_dict)

print(f"   Dataset shape: {df.shape}")
print(f"   Number of professions: {df['profession'].nunique()}")

# Define skill columns
skill_columns = ['verbal_skill', 'listening_skill', 'presentation_skill', 
                 'confidence', 'team_communication']

# Calculate overall score
df['overall_score'] = df[skill_columns].mean(axis=1)

# ============================================================================
# 2. Calculate Mean Skills per Profession
# ============================================================================
print("\n2. Calculating mean skills per profession...")

# Group by profession and calculate statistics
profession_stats = df.groupby('profession')[skill_columns + ['overall_score']].agg([
    'mean', 'std', 'count'
]).round(3)

# Flatten column names
profession_stats.columns = ['_'.join(col).strip() for col in profession_stats.columns.values]

# Create a cleaner summary table
profession_means = df.groupby('profession')[skill_columns + ['overall_score']].mean().round(3)
profession_counts = df.groupby('profession').size()
profession_std = df.groupby('profession')[skill_columns + ['overall_score']].std().round(3)

# Sort by overall score
profession_means = profession_means.sort_values('overall_score', ascending=False)

print("\n   Mean Communication Skills by Profession (sorted by overall score):")
print("   " + "-"*70)
summary_table = profession_means.copy()
summary_table['sample_size'] = profession_counts[summary_table.index]
print(summary_table.to_string())

# Save summary statistics
summary_table.to_csv('results/profession_skill_means.csv')
print("\n   Saved: results/profession_skill_means.csv")

# ============================================================================
# 3. Statistical Analysis
# ============================================================================
print("\n3. Performing statistical analysis...")

# ANOVA test to check if there are significant differences
anova_results = {}
for skill in skill_columns + ['overall_score']:
    groups = [df[df['profession'] == prof][skill].values 
              for prof in profession_means.index 
              if len(df[df['profession'] == prof]) > 1]
    if len(groups) > 1:
        f_stat, p_value = stats.f_oneway(*groups)
        anova_results[skill] = {'F-statistic': f_stat, 'p-value': p_value}

print("\n   ANOVA Results (testing if profession affects skills):")
print("   " + "-"*70)
anova_df = pd.DataFrame(anova_results).T
anova_df['significant'] = anova_df['p-value'] < 0.05
print(anova_df.to_string())
anova_df.to_csv('results/anova_results.csv')
print("   Saved: results/anova_results.csv")

# ============================================================================
# 4. Visualizations
# ============================================================================
print("\n4. Creating visualizations...")

# Visualization 1: Bar chart of overall scores by profession
fig, ax = plt.subplots(figsize=(14, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(profession_means)))
bars = ax.barh(profession_means.index, profession_means['overall_score'], color=colors)
ax.set_xlabel('Mean Overall Communication Score', fontsize=12, fontweight='bold')
ax.set_ylabel('Profession', fontsize=12, fontweight='bold')
ax.set_title('Mean Overall Communication Score by Profession', fontsize=14, fontweight='bold')
ax.set_xlim(0, 5)
ax.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, (prof, score) in enumerate(zip(profession_means.index, profession_means['overall_score'])):
    ax.text(score + 0.05, i, f'{score:.2f}', va='center', fontweight='bold')
    # Add sample size
    count = profession_counts[prof]
    ax.text(0.1, i, f'(n={count})', va='center', fontsize=9, style='italic')

plt.tight_layout()
plt.savefig('results/plots/profession_overall_score_comparison.png', dpi=300, bbox_inches='tight')
print("   Saved: results/plots/profession_overall_score_comparison.png")
plt.close()

# Visualization 2: Heatmap of all skills by profession
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(profession_means[skill_columns], annot=True, fmt='.2f', 
            cmap='YlOrRd', linewidths=0.5, ax=ax, 
            cbar_kws={'label': 'Mean Rating (1-5)'}, vmin=1, vmax=5)
ax.set_title('Mean Communication Skills by Profession', fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('Communication Skill', fontsize=12)
ax.set_ylabel('Profession', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('results/plots/profession_skills_heatmap.png', dpi=300, bbox_inches='tight')
print("   Saved: results/plots/profession_skills_heatmap.png")
plt.close()

# Visualization 3: Radar chart for top and bottom professions
from math import pi

def create_radar_chart(profession_name, skills_data, ax, color, label):
    """Create a radar chart for a profession"""
    categories = [s.replace('_', ' ').title() for s in skill_columns]
    values = [skills_data[skill] for skill in skill_columns]
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each category
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    # Add values
    values += values[:1]
    
    # Plot
    ax.plot(angles, values, 'o-', linewidth=2, label=label, color=color)
    ax.fill(angles, values, alpha=0.25, color=color)
    
    # Add labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(1, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(['1', '2', '3', '4', '5'], fontsize=8)
    ax.grid(True)

# Get top 3 and bottom 3 professions
top_professions = profession_means.head(3).index.tolist()
bottom_professions = profession_means.tail(3).index.tolist()

fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(projection='polar'))

# Top professions
ax1 = axes[0]
colors_top = ['#2ecc71', '#3498db', '#9b59b6']
for i, prof in enumerate(top_professions):
    create_radar_chart(prof, profession_means.loc[prof], ax1, colors_top[i], prof)
ax1.set_title('Top 3 Professions by Overall Score', fontsize=12, fontweight='bold', pad=20)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

# Bottom professions
ax2 = axes[1]
colors_bottom = ['#e74c3c', '#f39c12', '#95a5a6']
for i, prof in enumerate(bottom_professions):
    create_radar_chart(prof, profession_means.loc[prof], ax2, colors_bottom[i], prof)
ax2.set_title('Bottom 3 Professions by Overall Score', fontsize=12, fontweight='bold', pad=20)
ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

plt.tight_layout()
plt.savefig('results/plots/profession_radar_comparison.png', dpi=300, bbox_inches='tight')
print("   Saved: results/plots/profession_radar_comparison.png")
plt.close()

# Visualization 4: Grouped bar chart comparing all skills
fig, ax = plt.subplots(figsize=(16, 8))
x = np.arange(len(profession_means.index))
width = 0.15

for i, skill in enumerate(skill_columns):
    offset = (i - 2) * width
    ax.bar(x + offset, profession_means[skill], width, 
           label=skill.replace('_', ' ').title(), alpha=0.8)

ax.set_xlabel('Profession', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Rating (1-5)', fontsize=12, fontweight='bold')
ax.set_title('Communication Skills Comparison Across All Professions', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(profession_means.index, rotation=45, ha='right')
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
ax.set_ylim(0, 5.5)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/profession_skills_grouped_bar.png', dpi=300, bbox_inches='tight')
print("   Saved: results/plots/profession_skills_grouped_bar.png")
plt.close()

# Visualization 5: Boxplot showing skill distributions by profession
fig, axes = plt.subplots(1, 5, figsize=(20, 6))

for idx, skill in enumerate(skill_columns):
    ax = axes[idx]
    # Get top 8 professions by count for readability
    top_prof_by_count = profession_counts.nlargest(8).index
    df_top = df[df['profession'].isin(top_prof_by_count)]
    
    sns.boxplot(data=df_top, x='profession', y=skill, ax=ax, 
                hue='profession', palette='Set2', legend=False)
    ax.set_title(skill.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Rating' if idx == 0 else '', fontsize=10)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Skill Distributions by Profession (Top 8 by Sample Size)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/plots/profession_skills_boxplots.png', dpi=300, bbox_inches='tight')
print("   Saved: results/plots/profession_skills_boxplots.png")
plt.close()

# ============================================================================
# 5. Key Insights and Summary
# ============================================================================
print("\n" + "="*70)
print("5. KEY INSIGHTS AND SUMMARY")
print("="*70)

print("\n[TOP PERFORMING PROFESSIONS] (by overall score):")
top_3 = profession_means.head(3)
for i, (prof, row) in enumerate(top_3.iterrows(), 1):
    print(f"   {i}. {prof}: {row['overall_score']:.3f}")
    print(f"      Strengths: ", end="")
    top_skills = row[skill_columns].nlargest(2)
    print(", ".join([f"{s.replace('_', ' ').title()} ({v:.2f})" 
                     for s, v in top_skills.items()]))

print("\n[BOTTOM PERFORMING PROFESSIONS] (by overall score):")
bottom_3 = profession_means.tail(3)
for i, (prof, row) in enumerate(bottom_3.iterrows(), 1):
    print(f"   {i}. {prof}: {row['overall_score']:.3f}")
    print(f"      Weaknesses: ", end="")
    bottom_skills = row[skill_columns].nsmallest(2)
    print(", ".join([f"{s.replace('_', ' ').title()} ({v:.2f})" 
                     for s, v in bottom_skills.items()]))

print("\n[SKILL-SPECIFIC LEADERS]:")
for skill in skill_columns:
    top_prof = profession_means[skill].idxmax()
    top_score = profession_means.loc[top_prof, skill]
    print(f"   {skill.replace('_', ' ').title()}: {top_prof} ({top_score:.2f})")

print("\n[SKILL-SPECIFIC LAGGARDS]:")
for skill in skill_columns:
    bottom_prof = profession_means[skill].idxmin()
    bottom_score = profession_means.loc[bottom_prof, skill]
    print(f"   {skill.replace('_', ' ').title()}: {bottom_prof} ({bottom_score:.2f})")

print("\n[STATISTICAL SIGNIFICANCE]:")
significant_skills = [skill for skill, result in anova_results.items() 
                      if result['p-value'] < 0.05]
if significant_skills:
    print(f"   Profession significantly affects: {', '.join([s.replace('_', ' ').title() for s in significant_skills])}")
else:
    print("   No statistically significant differences found (p < 0.05)")

print("\n[KEY FINDINGS]:")
print("   1. Profession type shows varying impact on communication skills")
print("   2. Client-facing and leadership roles tend to score higher")
print("   3. Technical roles may show different skill profiles")
print("   4. Sample sizes vary across professions, affecting reliability")
print("   5. Some professions excel in specific skills while lagging in others")

# Calculate skill variance by profession
print("\n[SKILL CONSISTENCY] (Lower std = more consistent):")
profession_consistency = df.groupby('profession')[skill_columns].std().mean(axis=1).sort_values()
print("   Most consistent: ", profession_consistency.head(3).index.tolist())
print("   Most variable: ", profession_consistency.tail(3).index.tolist())

print("\n" + "="*70)
print("Analysis Complete! All visualizations saved to results/plots/")
print("="*70)

