"""
Data cleaning functions for the Communication Skills Assessment web app
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
try:
    from src.utils import get_skill_columns, get_numerical_columns, get_categorical_columns
except ImportError:
    from utils import get_skill_columns, get_numerical_columns, get_categorical_columns

def detect_outliers_iqr(df, column, multiplier=1.5):
    """
    Detect outliers using Interquartile Range method
    
    Args:
        df: DataFrame
        column: Column name to check
        multiplier: IQR multiplier (default 1.5)
    
    Returns:
        tuple: (outlier_mask, lower_bound, upper_bound)
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    if IQR == 0:
        # Use a more lenient approach: flag values beyond 2 standard deviations
        mean_val = df[column].mean()
        std_val = df[column].std()
        if std_val > 0:
            lower_bound = mean_val - 2 * std_val
            upper_bound = mean_val + 2 * std_val
        else:
            lower_bound = Q1
            upper_bound = Q3
    else:
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    return outliers, lower_bound, upper_bound

def clean_data(df, handle_missing=True, remove_outliers=True, 
               outlier_multiplier=1.5, remove_invalid_patterns=True):
    """
    Clean the dataset based on user options
    
    Args:
        df: Raw DataFrame
        handle_missing: Whether to handle missing values
        remove_outliers: Whether to remove outliers
        outlier_multiplier: IQR multiplier for outlier detection
        remove_invalid_patterns: Whether to remove invalid response patterns
    
    Returns:
        tuple: (cleaned_df, removal_stats)
    """
    df_clean = df.copy()
    initial_rows = len(df_clean)
    
    removal_stats = {
        'initial_rows': initial_rows,
        'missing_values_filled': 0,
        'inconsistent_responses_removed': 0,
        'outliers_removed': 0,
        'final_rows': 0
    }
    
    # Step 1: Handle missing values
    if handle_missing:
        numerical_cols = get_numerical_columns()
        categorical_cols = get_categorical_columns()
        
        for col in numerical_cols:
            if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                if df_clean[col].dtype in ['int64', 'float64']:
                    median_val = df_clean[col].median()
                    df_clean[col].fillna(median_val, inplace=True)
                    removal_stats['missing_values_filled'] += df_clean[col].isnull().sum()
        
        for col in categorical_cols:
            if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                df_clean[col].fillna(mode_val, inplace=True)
                removal_stats['missing_values_filled'] += df_clean[col].isnull().sum()
    
    # Step 2: Remove inconsistent responses (all 1s or all 5s)
    if remove_invalid_patterns:
        skill_columns = get_skill_columns()
        available_skills = [col for col in skill_columns if col in df_clean.columns]
        
        if available_skills:
            all_ones = (df_clean[available_skills] == 1).all(axis=1)
            all_fives = (df_clean[available_skills] == 5).all(axis=1)
            inconsistent_mask = all_ones | all_fives
            
            removal_stats['inconsistent_responses_removed'] = inconsistent_mask.sum()
            df_clean = df_clean[~inconsistent_mask].copy()
    
    # Step 3: Remove outliers
    if remove_outliers:
        outlier_cols = ['age', 'years_experience']
        outlier_mask = pd.Series([False] * len(df_clean), index=df_clean.index)
        
        for col in outlier_cols:
            if col in df_clean.columns:
                outliers, _, _ = detect_outliers_iqr(df_clean, col, outlier_multiplier)
                outlier_mask |= outliers
        
        removal_stats['outliers_removed'] = outlier_mask.sum()
        df_clean = df_clean[~outlier_mask].copy()
    
    removal_stats['final_rows'] = len(df_clean)
    
    # Step 4: Encode categorical features
    # Encode gender (one-hot encoding)
    if 'gender' in df_clean.columns:
        gender_dummies = pd.get_dummies(df_clean['gender'], prefix='gender')
        df_clean = pd.concat([df_clean, gender_dummies], axis=1)
        df_clean.drop('gender', axis=1, inplace=True)
    
    # Encode profession (label encoding)
    profession_mapping = None
    if 'profession' in df_clean.columns:
        label_encoder = LabelEncoder()
        df_clean['profession_encoded'] = label_encoder.fit_transform(df_clean['profession'])
        
        # Save profession mapping
        profession_mapping = dict(zip(label_encoder.classes_, 
                                      label_encoder.transform(label_encoder.classes_)))
        mapping_df = pd.DataFrame(list(profession_mapping.items()), 
                                 columns=['profession', 'encoded_value'])
        mapping_path = Path('data/profession_mapping.csv')
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        mapping_df.to_csv(mapping_path, index=False)
        
        # Keep profession column for EDA (will be dropped in modeling)
        # Actually, let's keep it for now since EDA needs it
    
    return df_clean, removal_stats

