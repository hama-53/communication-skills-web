# Communication Skills Assessment - Data Mining Web App

A Streamlit web application for analyzing communication skills survey data through data cleaning, exploratory data analysis, and machine learning modeling.

## Features

- 📁 **Data Upload**: Upload your own CSV dataset or use the built-in sample data generator
- 🧹 **Data Cleaning**: Handle missing values, remove outliers, and filter invalid response patterns
- 📈 **Exploratory Data Analysis**: Generate visualizations including skill distributions, profession comparisons, and correlation heatmaps
- 🤖 **Machine Learning**: Train Linear Regression and Random Forest models to predict communication skills
- 📄 **Report Generation**: Generate comprehensive markdown reports summarizing your analysis
- 📥 **Download Results**: Download cleaned datasets and analysis reports

## Setup Instructions

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd communication_skills_web
   ```

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - streamlit
   - pandas
   - numpy
   - matplotlib
   - seaborn
   - scikit-learn

## Run Instructions

1. **Start the Streamlit app:**

   **Option 1 (Recommended):** Use Python module syntax (works if streamlit command is not in PATH):
   ```bash
   python -m streamlit run app.py
   ```

   **Option 2:** If streamlit command is available:
   ```bash
   streamlit run app.py
   ```

   **Option 3 (Windows):** Double-click `run_app.bat` file

2. **The app will open in your default web browser** (usually at `http://localhost:8501`)

3. **Navigate through the pages using the sidebar:**
   - **Upload / Data**: Upload your dataset or generate sample data
   - **Cleaning**: Clean your dataset with customizable options
   - **EDA**: Generate exploratory data analysis plots
   - **Modeling**: Train machine learning models
   - **Report / Download**: Generate and download reports

## Expected Dataset Format

Your CSV file should contain the following columns:

### Required Columns:

- **Demographics:**
  - `age` (integer): Age of respondent
  - `gender` (string): Gender (e.g., "Female", "Male", "Other")
  - `profession` (string): Professional category
  - `years_experience` (integer): Years of professional experience

- **Communication Skills (1-5 scale):**
  - `verbal_skill` (integer): Rating from 1 to 5
  - `listening_skill` (integer): Rating from 1 to 5
  - `presentation_skill` (integer): Rating from 1 to 5
  - `confidence` (integer): Rating from 1 to 5
  - `team_communication` (integer): Rating from 1 to 5

### Example Dataset Structure:

```csv
age,gender,profession,years_experience,verbal_skill,listening_skill,presentation_skill,confidence,team_communication
25,Female,Engineer,3,4,4,3,4,4
30,Male,Manager,8,5,5,5,5,5
22,Female,Teacher,0,3,3,4,3,3
```

## Project Structure

```
communication_skills_web/
├── app.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── data_generation.py  # Sample data generation
│   ├── cleaning.py         # Data cleaning functions
│   ├── eda.py             # Exploratory data analysis
│   ├── modeling.py         # Machine learning models
│   ├── report.py           # Report generation
│   └── utils.py            # Utility functions
├── data/
│   └── sample_raw.csv      # Generated sample data
├── results/
│   └── plots/              # Generated visualization plots
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Usage Guide

### 1. Upload / Data Page

- **Upload CSV**: Use the file uploader to upload your dataset
- **Use Sample Dataset**: Click the button to generate a sample dataset with 500 rows
- The page displays dataset overview, preview, data types, and missing values

### 2. Cleaning Page

- **Handle Missing Values**: Fill missing values with median (numeric) or mode (categorical)
- **Remove Outliers**: Use IQR method with customizable multiplier (default: 1.5)
- **Remove Invalid Patterns**: Remove rows where all skill columns are identical and extreme (all 1s or all 5s)
- View cleaning statistics and download cleaned CSV

### 3. EDA Page

- **Generate Plots**: Click to generate all EDA visualizations
- **Interactive Plots**: View individual plots (skill distributions, profession comparison, correlation heatmap)
- All plots are saved to `results/plots/` directory

### 4. Modeling Page

- **Train Models**: Train Linear Regression and Random Forest models
- **View Performance**: See RMSE and R² scores for both models
- **Feature Importance**: View top features from Random Forest model
- **Predictions Table**: Compare actual vs predicted values

### 5. Report / Download Page

- **Generate Report**: Create a comprehensive markdown report
- **Download Report**: Download the generated report as `.md` file
- **Download Cleaned CSV**: Download the cleaned dataset

## Features & Validation

- ✅ Input validation for dataset columns
- ✅ Error handling with user-friendly messages
- ✅ Automatic directory creation
- ✅ Session state management for data persistence
- ✅ Baseline model comparison
- ✅ Comprehensive reporting

## Troubleshooting

### Common Issues:

1. **Module not found errors:**
   - Make sure you're in the `communication_skills_web` directory
   - Ensure all packages are installed: `pip install -r requirements.txt`

2. **Dataset validation errors:**
   - Check that your CSV has all required columns
   - Ensure skill columns contain values between 1 and 5

3. **Plot generation errors:**
   - Make sure the dataset has been loaded
   - Check that required columns (e.g., 'profession') exist

## Notes

- The app uses Streamlit's session state to maintain data across pages
- All generated files are saved in the `data/` and `results/` directories
- Sample data generation uses a random seed for reproducibility

## License

This project is part of a data science course/portfolio project.

---

**Enjoy analyzing communication skills data! 📊**

