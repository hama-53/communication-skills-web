import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("Machine Learning Models for Communication Skill Prediction")
print("="*60)

# Load cleaned data
print("\n1. Loading cleaned survey data...")
df = pd.read_csv('data/cleaned_survey.csv')
print(f"   Dataset shape: {df.shape}")

# Define skill columns
skill_columns = ['verbal_skill', 'listening_skill', 'presentation_skill', 
                 'confidence', 'team_communication']

# Create overall_score as mean of skill columns
print("\n2. Creating overall_score as mean of skill columns...")
df['overall_score'] = df[skill_columns].mean(axis=1)
print(f"   Overall score statistics:")
print(f"   Mean: {df['overall_score'].mean():.3f}")
print(f"   Std: {df['overall_score'].std():.3f}")
print(f"   Min: {df['overall_score'].min():.3f}")
print(f"   Max: {df['overall_score'].max():.3f}")

# Prepare features
# Exclude individual skill columns and the target variable
# We'll use demographic and background features to predict overall communication skill
feature_columns = ['age', 'years_experience', 'gender_Female', 'gender_Male', 
                   'gender_Other', 'profession_encoded']

X = df[feature_columns].copy()
y = df['overall_score'].copy()

print(f"\n3. Feature preparation...")
print(f"   Features used: {feature_columns}")
print(f"   Number of features: {len(feature_columns)}")
print(f"   Target variable: overall_score")

# Convert boolean columns to int for better compatibility
bool_columns = ['gender_Female', 'gender_Male', 'gender_Other']
for col in bool_columns:
    if col in X.columns:
        X[col] = X[col].astype(int)

print(f"\n   Feature statistics:")
print(X.describe())

# Train/test split
print("\n4. Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Test set: {X_test.shape[0]} samples")
print(f"   Train target mean: {y_train.mean():.3f}")
print(f"   Test target mean: {y_test.mean():.3f}")

# ============================================================================
# Model 1: Linear Regression
# ============================================================================
print("\n" + "="*60)
print("5. Training Linear Regression Model...")
print("="*60)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predictions
y_train_pred_lr = lr_model.predict(X_train)
y_test_pred_lr = lr_model.predict(X_test)

# Evaluation
train_rmse_lr = np.sqrt(mean_squared_error(y_train, y_train_pred_lr))
test_rmse_lr = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))
train_r2_lr = r2_score(y_train, y_train_pred_lr)
test_r2_lr = r2_score(y_test, y_test_pred_lr)

print(f"\nLinear Regression Results:")
print(f"  Training RMSE: {train_rmse_lr:.4f}")
print(f"  Test RMSE:     {test_rmse_lr:.4f}")
print(f"  Training R²:   {train_r2_lr:.4f}")
print(f"  Test R²:       {test_r2_lr:.4f}")

# Feature importance (coefficients for Linear Regression)
print(f"\nLinear Regression Feature Importance (Coefficients):")
lr_feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'coefficient': lr_model.coef_,
    'abs_coefficient': np.abs(lr_model.coef_)
}).sort_values('abs_coefficient', ascending=False)

for idx, row in lr_feature_importance.iterrows():
    print(f"  {row['feature']:20s}: {row['coefficient']:8.4f}")

# ============================================================================
# Model 2: Random Forest Regressor
# ============================================================================
print("\n" + "="*60)
print("6. Training Random Forest Regressor Model...")
print("="*60)

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Predictions
y_train_pred_rf = rf_model.predict(X_train)
y_test_pred_rf = rf_model.predict(X_test)

# Evaluation
train_rmse_rf = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
test_rmse_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
train_r2_rf = r2_score(y_train, y_train_pred_rf)
test_r2_rf = r2_score(y_test, y_test_pred_rf)

print(f"\nRandom Forest Results:")
print(f"  Training RMSE: {train_rmse_rf:.4f}")
print(f"  Test RMSE:     {test_rmse_rf:.4f}")
print(f"  Training R²:   {train_r2_rf:.4f}")
print(f"  Test R²:       {test_r2_rf:.4f}")

# Feature importance
print(f"\nRandom Forest Feature Importance:")
rf_feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

for idx, row in rf_feature_importance.iterrows():
    print(f"  {row['feature']:20s}: {row['importance']:8.4f}")

# ============================================================================
# Model Comparison Summary
# ============================================================================
print("\n" + "="*60)
print("7. Model Comparison Summary")
print("="*60)

comparison_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'Train RMSE': [train_rmse_lr, train_rmse_rf],
    'Test RMSE': [test_rmse_lr, test_rmse_rf],
    'Train R²': [train_r2_lr, train_r2_rf],
    'Test R²': [test_r2_lr, test_r2_rf]
})

print("\n" + comparison_df.to_string(index=False))

# Determine best model
if test_r2_rf > test_r2_lr:
    best_model = "Random Forest"
    best_test_r2 = test_r2_rf
    best_test_rmse = test_rmse_rf
else:
    best_model = "Linear Regression"
    best_test_r2 = test_r2_lr
    best_test_rmse = test_rmse_lr

print(f"\nBest Model: {best_model}")
print(f"  Test R²:   {best_test_r2:.4f}")
print(f"  Test RMSE: {best_test_rmse:.4f}")

# Save results
print("\n8. Saving results...")
comparison_df.to_csv('results/model_comparison.csv', index=False)
lr_feature_importance.to_csv('results/linear_regression_feature_importance.csv', index=False)
rf_feature_importance.to_csv('results/random_forest_feature_importance.csv', index=False)
print("   Saved: results/model_comparison.csv")
print("   Saved: results/linear_regression_feature_importance.csv")
print("   Saved: results/random_forest_feature_importance.csv")

print("\n" + "="*60)
print("Machine Learning Model Training Complete!")
print("="*60)

# Additional insights
print("\nKey Insights:")
print("- Lower RMSE indicates better prediction accuracy")
print("- Higher R² (closer to 1.0) indicates better model fit")
print("- Feature importance shows which factors most influence communication skills")
if test_r2_lr < 0.1 and test_r2_rf < 0.1:
    print("- Note: Low R² values suggest demographic features alone have limited")
    print("  predictive power for communication skills. Individual skill ratings")
    print("  would provide better predictions, but were excluded to test")
    print("  background-based prediction capability.")

