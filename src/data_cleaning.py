import pandas as pd
import numpy as np
import os
from pathlib import Path

# ============================================================================
# DEBUG MODE CONFIGURATION
# ============================================================================
DEBUG_MODE = True  # Set to False to use full dataset

def run_cleaning():
    """Main function to run data cleaning pipeline"""
    
    # Load the raw survey data
    print("Loading raw_survey.csv...")
    df = pd.read_csv('data/raw_survey.csv')
    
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
    
    # Track initial state
    initial_rows = len(df)
    initial_profession_counts = df['profession'].value_counts().to_dict()
    
    # ========================================================================
    # DEBUG MODE: Use sample data if enabled
    # ========================================================================
    if DEBUG_MODE:
        print("\n[DEBUG MODE ON] - USING SAMPLE DATA")
        if len(df) > 30:
            df = df.sample(n=30, random_state=42).reset_index(drop=True)
            print(f"Sampled {len(df)} rows for debugging")
    
    # Assert dataset is not empty
    assert len(df) > 0, "ERROR: Dataset is empty after loading!"
    
    # Step 1: Handle missing values
    print("\n" + "="*60)
    print("Step 1: Handling missing values...")
    print("="*60)
    missing_before = df.isnull().sum()
    print(f"Missing values before cleaning:\n{missing_before[missing_before > 0]}\n")
    
    # Track removal reasons
    removal_reasons = {
        'missing_values': 0,
        'inconsistent_responses': 0,
        'outliers': 0
    }
    
    # For numerical columns, fill with median
    numerical_cols = ['age', 'years_experience', 'verbal_skill', 'listening_skill', 
                      'presentation_skill', 'confidence', 'team_communication']
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled missing values in {col} with median: {median_val}")
    
    # For categorical columns, fill with mode
    categorical_cols = ['gender', 'profession']
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
            df[col].fillna(mode_val, inplace=True)
            print(f"  Filled missing values in {col} with mode: {mode_val}")
    
    missing_after = df.isnull().sum()
    print(f"Missing values after cleaning: {missing_after.sum()}\n")
    
    # ========================================================================
    # STEP 2: SANITY CHECKS - After Cleaning Missing Values
    # ========================================================================
    print("\n" + "="*60)
    print("SANITY CHECKS - After Cleaning Missing Values")
    print("="*60)
    print(f"Total missing values: {missing_after.sum()}")
    duplicate_count = df.duplicated().sum()
    print(f"Duplicate row count: {duplicate_count}")
    
    skill_columns = ['verbal_skill', 'listening_skill', 'presentation_skill', 
                     'confidence', 'team_communication']
    print(f"\nMin and Max for each skill column:")
    for skill in skill_columns:
        print(f"  {skill}: min={df[skill].min()}, max={df[skill].max()}")
    
    # Step 2: Remove inconsistent responses (all 1s or all 5s in skill columns)
    print("\n" + "="*60)
    print("Step 2: Removing inconsistent responses...")
    print("="*60)
    
    # Create a mask for rows where all skills are 1 or all are 5
    all_ones = (df[skill_columns] == 1).all(axis=1)
    all_fives = (df[skill_columns] == 5).all(axis=1)
    inconsistent_mask = all_ones | all_fives
    
    inconsistent_count = inconsistent_mask.sum()
    removal_reasons['inconsistent_responses'] = inconsistent_count
    print(f"  Found {inconsistent_count} inconsistent responses (all 1s or all 5s)")
    print(f"  Removing {inconsistent_count} rows...")
    
    df = df[~inconsistent_mask].copy()
    print(f"  Dataset shape after removing inconsistent responses: {df.shape}\n")
    
    # Step 3: Detect and handle outliers using IQR
    print("\n" + "="*60)
    print("Step 3: Detecting outliers using IQR method...")
    print("="*60)
    
    def detect_outliers_iqr(df, column):
        """Detect outliers using Interquartile Range method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        # Handle case where IQR is 0 or very small (e.g., many identical values)
        if IQR == 0:
            # Use a more lenient approach: flag values beyond 2 standard deviations
            mean_val = df[column].mean()
            std_val = df[column].std()
            if std_val > 0:
                lower_bound = mean_val - 2 * std_val
                upper_bound = mean_val + 2 * std_val
            else:
                # If std is also 0, no outliers
                lower_bound = Q1
                upper_bound = Q3
        else:
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
        
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        return outliers, lower_bound, upper_bound
    
    # Detect outliers for numerical columns (excluding skill columns which are bounded 1-5)
    outlier_cols = ['age', 'years_experience']
    outlier_mask = pd.Series([False] * len(df), index=df.index)
    
    for col in outlier_cols:
        outliers, lower_bound, upper_bound = detect_outliers_iqr(df, col)
        outlier_count = outliers.sum()
        print(f"  {col}: {outlier_count} outliers detected (bounds: [{lower_bound:.2f}, {upper_bound:.2f}])")
        if outlier_count > 0:
            print(f"    Outlier values: {df.loc[outliers, col].unique()[:10].tolist()}")
        outlier_mask |= outliers
    
    # Remove outliers
    outlier_count = outlier_mask.sum()
    removal_reasons['outliers'] = outlier_count
    print(f"\n  Total rows with outliers: {outlier_count}")
    print(f"  Removing {outlier_count} rows with outliers...")
    df = df[~outlier_mask].copy()
    
    print(f"  Dataset shape after removing outliers: {df.shape}\n")
    
    # Step 4: Encode categorical features
    print("\n" + "="*60)
    print("Step 4: Encoding categorical features...")
    print("="*60)
    
    # Create a copy of original categorical columns for reference
    df_encoded = df.copy()
    
    # Encode gender (using one-hot encoding or label encoding)
    # Using one-hot encoding for gender
    gender_dummies = pd.get_dummies(df['gender'], prefix='gender')
    df_encoded = pd.concat([df_encoded, gender_dummies], axis=1)
    df_encoded.drop('gender', axis=1, inplace=True)
    print(f"  Encoded 'gender' using one-hot encoding: {gender_dummies.columns.tolist()}")
    
    # Encode profession (using label encoding since there are many categories)
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    df_encoded['profession_encoded'] = label_encoder.fit_transform(df['profession'])
    
    # Store the mapping for reference
    profession_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(f"  Encoded 'profession' using label encoding (mapped {len(profession_mapping)} professions)")
    
    # Track profession counts before dropping
    final_profession_counts = df['profession'].value_counts().to_dict()
    
    # Drop the original profession column
    df_encoded.drop('profession', axis=1, inplace=True)
    
    print(f"  Final columns after encoding: {df_encoded.columns.tolist()}\n")
    
    # ========================================================================
    # STEP 4: ASSERTIONS (AUTOMATIC FAILURE)
    # ========================================================================
    print("\n" + "="*60)
    print("ASSERTIONS - Data Validation")
    print("="*60)
    
    # Assert dataset is not empty
    assert len(df_encoded) > 0, "ERROR: Dataset is empty after cleaning!"
    print("[OK] Dataset is not empty")
    
    # Assert no missing values remain
    missing_final = df_encoded.isnull().sum().sum()
    assert missing_final == 0, f"ERROR: {missing_final} missing values remain after cleaning!"
    print("[OK] No missing values remain")
    
    # Assert skill columns are within range 1-5
    for skill in skill_columns:
        assert df_encoded[skill].min() >= 1, f"ERROR: {skill} has values below 1!"
        assert df_encoded[skill].max() <= 5, f"ERROR: {skill} has values above 5!"
    print("[OK] All skill columns are within range 1-5")
    
    # Assert profession_encoded has at least 2 unique values
    unique_professions = df_encoded['profession_encoded'].nunique()
    assert unique_professions >= 2, f"ERROR: profession_encoded has only {unique_professions} unique value(s), need at least 2!"
    print(f"[OK] Profession column has {unique_professions} unique values")
    
    # Assert years_experience is >= 0
    assert df_encoded['years_experience'].min() >= 0, "ERROR: years_experience has negative values!"
    print("[OK] years_experience is >= 0")
    
    print("\nAll assertions passed! [OK]")
    
    # Step 5: Save cleaned data
    output_path = 'data/cleaned_survey.csv'
    df_encoded.to_csv(output_path, index=False)
    
    # ========================================================================
    # STEP 3: OUTPUT VERIFICATION
    # ========================================================================
    print("\n" + "="*60)
    print("OUTPUT VERIFICATION")
    print("="*60)
    
    # Verify file exists
    if not os.path.exists(output_path):
        raise Exception(f"ERROR: Output file {output_path} was not created!")
    
    # Print file size
    file_size_kb = os.path.getsize(output_path) / 1024
    print(f"[OK] File exists: {output_path}")
    print(f"[OK] File size: {file_size_kb:.2f} KB")
    
    # ========================================================================
    # STEP 7: DIAGNOSTIC CHECKS
    # ========================================================================
    print("\n" + "="*60)
    print("DIAGNOSTIC CHECKS")
    print("="*60)
    
    rows_removed = initial_rows - len(df_encoded)
    print(f"Rows removed: {rows_removed}")
    print(f"  - Missing values: {removal_reasons['missing_values']}")
    print(f"  - Inconsistent responses: {removal_reasons['inconsistent_responses']}")
    print(f"  - Outliers: {removal_reasons['outliers']}")
    
    print(f"\nProfession counts before cleaning:")
    for prof, count in sorted(initial_profession_counts.items()):
        print(f"  {prof}: {count}")
    
    print(f"\nProfession counts after cleaning:")
    for prof, count in sorted(final_profession_counts.items()):
        print(f"  {prof}: {count}")
    
    print("\n" + "=" * 60)
    print("Data cleaning complete!")
    print("=" * 60)
    print(f"\nFinal dataset shape: {df_encoded.shape}")
    print(f"\nDataset summary:")
    print(df_encoded.describe())
    print(f"\nCleaned data saved to: {output_path}")
    print(f"\nFirst few rows of cleaned data:")
    print(df_encoded.head())
    
    # Save profession mapping for reference
    mapping_df = pd.DataFrame(list(profession_mapping.items()), columns=['profession', 'encoded_value'])
    mapping_df.to_csv('data/profession_mapping.csv', index=False)
    print(f"\nProfession encoding mapping saved to: data/profession_mapping.csv")
    
    print("\n[SUCCESS] data_cleaning.py finished successfully")
    
    return df_encoded

if __name__ == "__main__":
    run_cleaning()
