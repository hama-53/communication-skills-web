"""
Utility functions for the Communication Skills Assessment web app
"""
import pandas as pd
from pathlib import Path

def ensure_directories():
    """Ensure required directories exist"""
    Path('data').mkdir(exist_ok=True)
    Path('results/plots').mkdir(parents=True, exist_ok=True)

def validate_dataset(df):
    """
    Validate that the dataset has the required columns
    
    Returns:
        tuple: (is_valid, error_message)
    """
    required_columns = [
        'age', 'gender', 'profession', 'years_experience',
        'verbal_skill', 'listening_skill', 'presentation_skill',
        'confidence', 'team_communication'
    ]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        return False, f"Missing required columns: {', '.join(missing_columns)}"
    
    # Validate skill columns are in range 1-5
    skill_columns = ['verbal_skill', 'listening_skill', 'presentation_skill',
                     'confidence', 'team_communication']
    
    for col in skill_columns:
        if col in df.columns:
            if df[col].min() < 1 or df[col].max() > 5:
                return False, f"Column {col} has values outside range 1-5"
    
    return True, "Dataset is valid"

def get_skill_columns():
    """Return list of skill column names"""
    return ['verbal_skill', 'listening_skill', 'presentation_skill',
            'confidence', 'team_communication']

def get_numerical_columns():
    """Return list of numerical column names"""
    return ['age', 'years_experience'] + get_skill_columns()

def get_categorical_columns():
    """Return list of categorical column names"""
    return ['gender', 'profession']

