"""
Machine Learning modeling functions for the Communication Skills Assessment web app
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
try:
    from src.utils import get_skill_columns
except ImportError:
    from utils import get_skill_columns

def prepare_features(df):
    """
    Prepare features for modeling
    
    Args:
        df: DataFrame with raw data
    
    Returns:
        tuple: (X, y, feature_names)
    """
    df_work = df.copy()
    
    # Create overall_score
    skill_columns = get_skill_columns()
    available_skills = [col for col in skill_columns if col in df_work.columns]
    
    if not available_skills:
        raise ValueError("No skill columns found in dataset")
    
    df_work['overall_score'] = df_work[available_skills].mean(axis=1)
    y = df_work['overall_score'].copy()
    
    # Encode categorical features
    # Gender: one-hot encoding (only if not already encoded)
    if 'gender' in df_work.columns:
        gender_dummies = pd.get_dummies(df_work['gender'], prefix='gender')
        df_work = pd.concat([df_work, gender_dummies], axis=1)
        df_work.drop('gender', axis=1, inplace=True)
    
    # Profession: label encoding (only if not already encoded)
    if 'profession' in df_work.columns and 'profession_encoded' not in df_work.columns:
        label_encoder = LabelEncoder()
        df_work['profession_encoded'] = label_encoder.fit_transform(df_work['profession'])
        df_work.drop('profession', axis=1, inplace=True)
    elif 'profession' in df_work.columns:
        # profession_encoded already exists, just drop profession
        df_work.drop('profession', axis=1, inplace=True)
    
    # Select feature columns
    feature_columns = []
    for col in ['age', 'years_experience', 'profession_encoded']:
        if col in df_work.columns:
            feature_columns.append(col)
    
    # Add gender columns
    gender_cols = [col for col in df_work.columns if col.startswith('gender_')]
    feature_columns.extend(gender_cols)
    
    # Remove skill columns and target
    exclude_cols = available_skills + ['overall_score']
    feature_columns = [col for col in feature_columns if col not in exclude_cols]
    
    X = df_work[feature_columns].copy()
    
    # Convert boolean to int
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
    
    return X, y, feature_columns

def train_models(X, y, test_size=0.2, random_state=42):
    """
    Train Linear Regression and Random Forest models
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Test set size
        random_state: Random seed
    
    Returns:
        dict: Model results and metrics
    """
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )
    
    # Baseline: mean predictor
    baseline_pred = np.full_like(y_test, y_train.mean())
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    baseline_r2 = r2_score(y_test, baseline_pred)
    
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_train_pred_lr = lr_model.predict(X_train)
    y_test_pred_lr = lr_model.predict(X_test)
    
    train_rmse_lr = np.sqrt(mean_squared_error(y_train, y_train_pred_lr))
    test_rmse_lr = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))
    train_r2_lr = r2_score(y_train, y_train_pred_lr)
    test_r2_lr = r2_score(y_test, y_test_pred_lr)
    
    # Random Forest
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_train_pred_rf = rf_model.predict(X_train)
    y_test_pred_rf = rf_model.predict(X_test)
    
    train_rmse_rf = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
    test_rmse_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
    train_r2_rf = r2_score(y_train, y_train_pred_rf)
    test_r2_rf = r2_score(y_test, y_test_pred_rf)
    
    # Feature importance for Random Forest
    rf_feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    results = {
        'baseline_rmse': baseline_rmse,
        'baseline_r2': baseline_r2,
        'lr_model': lr_model,
        'rf_model': rf_model,
        'lr_train_rmse': train_rmse_lr,
        'lr_test_rmse': test_rmse_lr,
        'lr_train_r2': train_r2_lr,
        'lr_test_r2': test_r2_lr,
        'rf_train_rmse': train_rmse_rf,
        'rf_test_rmse': test_rmse_rf,
        'rf_train_r2': train_r2_rf,
        'rf_test_r2': test_r2_rf,
        'rf_feature_importance': rf_feature_importance,
        'X_test': X_test,
        'y_test': y_test,
        'y_test_pred_lr': y_test_pred_lr,
        'y_test_pred_rf': y_test_pred_rf,
        'feature_names': X.columns.tolist()
    }
    
    return results

