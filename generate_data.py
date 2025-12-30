"""
Standalone script to generate synthetic survey dataset for Communication Skills Assessment

Usage:
    python generate_data.py

This script generates a realistic synthetic dataset and saves it to data/raw_survey.csv
"""
import pandas as pd
import numpy as np
from pathlib import Path

def main():
    """Generate synthetic survey dataset"""
    
    print("="*60)
    print("Generating Synthetic Survey Dataset")
    print("="*60)
    
    # Configuration
    n = 500  # Number of rows
    random_state = 42  # For reproducibility
    output_path = "data/raw_survey.csv"
    
    print(f"\nGenerating {n} rows of survey data...")
    print(f"Output file: {output_path}")
    
    # Set random seed
    np.random.seed(random_state)
    
    # Create data directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Generate age (realistic distribution: 22-65, slightly skewed towards younger)
    age = np.random.gamma(shape=2, scale=8, size=n)
    age = np.clip(age, 22, 65).astype(int)
    
    # Generate gender (realistic distribution: 60% female, 40% male)
    gender = np.random.choice(['Female', 'Male', 'Other'], size=n, p=[0.60, 0.38, 0.02])
    
    # Generate profession (realistic distribution across various fields)
    professions = [
        'Teacher', 'Engineer', 'Nurse', 'Sales Representative', 'Manager',
        'Consultant', 'Marketing Specialist', 'HR Professional', 'Doctor',
        'Software Developer', 'Accountant', 'Lawyer', 'Designer', 'Researcher',
        'Customer Service', 'Project Manager', 'Analyst', 'Administrator'
    ]
    probs = np.array([0.08, 0.10, 0.07, 0.09, 0.08, 0.06, 0.07, 0.05, 0.04,
                      0.08, 0.05, 0.04, 0.05, 0.04, 0.06, 0.05, 0.04, 0.01])
    probs = probs / probs.sum()
    profession = np.random.choice(professions, size=n, p=probs)
    
    # Generate years_experience (correlated with age, but with some variation)
    years_experience = []
    for a in age:
        max_exp = max(0, a - 22)
        exp = np.random.normal(loc=max_exp * 0.8, scale=max_exp * 0.3)
        exp = max(0, min(exp, max_exp + 5))
        years_experience.append(int(round(exp)))
    
    # Generate communication skills (1-5 scale)
    # Skills are somewhat correlated - people with good communication tend to score well across all
    base_ability = np.random.normal(loc=3.0, scale=0.8, size=n)
    base_ability = np.clip(base_ability, 1, 5)
    
    # Generate individual skills with some correlation to base ability
    verbal_skill = np.clip(base_ability + np.random.normal(0, 0.6, n), 1, 5)
    listening_skill = np.clip(base_ability + np.random.normal(0, 0.5, n), 1, 5)
    presentation_skill = np.clip(base_ability + np.random.normal(0, 0.7, n), 1, 5)
    confidence = np.clip(base_ability + np.random.normal(0, 0.8, n), 1, 5)
    team_communication = np.clip(base_ability + np.random.normal(0, 0.6, n), 1, 5)
    
    # Round to nearest integer (1-5 scale)
    verbal_skill = np.round(verbal_skill).astype(int)
    listening_skill = np.round(listening_skill).astype(int)
    presentation_skill = np.round(presentation_skill).astype(int)
    confidence = np.round(confidence).astype(int)
    team_communication = np.round(team_communication).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'profession': profession,
        'years_experience': years_experience,
        'verbal_skill': verbal_skill,
        'listening_skill': listening_skill,
        'presentation_skill': presentation_skill,
        'confidence': confidence,
        'team_communication': team_communication
    })
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"\n[SUCCESS] Dataset generated successfully!")
    print(f"  File: {output_path}")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    print(f"\nDataset preview:")
    print(df.head())
    print(f"\nDataset statistics:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError generating dataset: {e}")
        raise

