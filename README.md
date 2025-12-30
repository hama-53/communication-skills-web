# Communication Skills Assessment – Data Mining

## Project Overview

This is a comprehensive data science project that analyzes communication skills across different professional populations. The project combines traditional data analysis scripts with a modern Streamlit web application to provide both command-line and interactive analysis capabilities.

**Problem Statement**: Understanding communication skill patterns across professions is crucial for organizational development, recruitment, and training programs. This project addresses this need by providing tools to analyze survey data, identify patterns, and build predictive models for communication competency assessment.

**Key Features**:
- Synthetic data generation for communication skills surveys
- Comprehensive data cleaning and preprocessing
- Exploratory data analysis with visualizations
- Machine learning models for skill prediction
- Interactive web application for easy analysis
- Professional reporting capabilities

---

## Installation Instructions

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd DataScience_project
   ```

2. **Create a virtual environment (recommended but optional):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - pandas - Data manipulation and analysis
   - numpy - Numerical computing
   - matplotlib - Plotting and visualization
   - seaborn - Statistical data visualization
   - scikit-learn - Machine learning
   - streamlit - Web application framework

---

## Usage

This project supports two usage modes: command-line scripts and a web application.

### Command-Line Usage

#### 1. Generate Dataset

First, generate the synthetic survey dataset:

```bash
python generate_data.py
```

This creates `data/raw_survey.csv` with 500 rows of survey data.

#### 2. Run Data Cleaning

Clean the raw dataset:

```bash
python src/data_cleaning.py
```

This will:
- Handle missing values
- Remove outliers
- Filter invalid response patterns
- Encode categorical features
- Save cleaned data to `data/cleaned_survey.csv`

#### 3. Run Exploratory Data Analysis

Generate visualizations and analysis:

```bash
python src/eda.py
```

This creates plots in `results/plots/` including:
- Skill distribution histograms
- Profession comparison boxplots
- Correlation heatmaps

#### 4. Train Machine Learning Models

Build and evaluate predictive models:

```bash
python src/model.py
```

This trains Linear Regression and Random Forest models and saves results to `results/`.

#### 5. Run Complete Pipeline

Execute all steps in sequence:

```bash
python main.py
```

This runs cleaning, EDA, and modeling in order with progress tracking.

#### 6. Analyze Profession Skills

Generate profession-specific analysis:

```bash
python analyze_profession_skills.py
```

This creates detailed profession comparisons and statistics.

### Web Application Usage

The project includes a Streamlit web application for interactive analysis.

#### 1. Navigate to Web App Directory

```bash
cd communication_skills_web
```

#### 2. Start the Streamlit App

```bash
python -m streamlit run app.py
```

Or on Windows, double-click `run_app.bat`.

#### 3. Access the Application

The app will automatically open in your browser at:
```
http://localhost:8501
```

#### 4. Use the Web Interface

The app has 5 pages accessible via the sidebar:

1. **Upload / Data**: Upload your CSV or generate sample data
2. **Cleaning**: Clean your dataset with customizable options
3. **EDA**: Generate and view exploratory data analysis plots
4. **Modeling**: Train and evaluate machine learning models
5. **Report / Download**: Generate and download analysis reports

---

## Project Structure

```
DataScience_project/
├── README.md                    # This file
├── requirements.txt            # Python dependencies
├── generate_data.py            # Data generation script
├── main.py                     # Pipeline orchestrator
├── .gitignore                  # Git ignore patterns
│
├── src/                        # Source code modules
│   ├── data_cleaning.py        # Data cleaning pipeline
│   ├── eda.py                  # Exploratory data analysis
│   └── model.py                # Machine learning models
│
├── data/                       # Data files
│   ├── raw_survey.csv          # Original survey data
│   ├── cleaned_survey.csv      # Processed data
│   └── profession_mapping.csv  # Profession encoding lookup
│
├── results/                    # Analysis results
│   ├── plots/                  # Generated visualizations
│   ├── model_comparison.csv     # ML model metrics
│   └── *.csv                   # Other analysis outputs
│
├── communication_skills_web/   # Streamlit web application
│   ├── app.py                  # Main Streamlit app
│   ├── README.md               # Web app documentation
│   ├── requirements.txt        # Web app dependencies
│   ├── run_app.bat             # Windows launcher
│   └── src/                    # Web app modules
│       ├── data_generation.py
│       ├── cleaning.py
│       ├── eda.py
│       ├── modeling.py
│       ├── report.py
│       └── utils.py
│
├── build_ml_models.py          # ML training script
├── exploratory_data_analysis.py
├── analyze_profession_skills.py
└── report.md                   # Academic project report
```

### Main Folders Explained

- **`src/`**: Contains modular Python scripts for data cleaning, EDA, and modeling
- **`data/`**: Stores input datasets (raw) and processed datasets (cleaned)
- **`results/`**: Contains all analysis outputs including plots and CSV reports
- **`communication_skills_web/`**: Complete Streamlit web application with its own structure

---

## Dataset Format

The project expects CSV files with the following columns:

**Required Columns:**
- `age` (integer): Respondent age
- `gender` (string): "Female", "Male", or "Other"
- `profession` (string): Professional category
- `years_experience` (integer): Years of professional experience
- `verbal_skill` (integer, 1-5): Verbal communication rating
- `listening_skill` (integer, 1-5): Listening ability rating
- `presentation_skill` (integer, 1-5): Presentation ability rating
- `confidence` (integer, 1-5): Communication confidence rating
- `team_communication` (integer, 1-5): Team communication rating

---

## Features

- ✅ **Data Generation**: Create realistic synthetic survey datasets
- ✅ **Data Cleaning**: Comprehensive preprocessing with outlier removal
- ✅ **Exploratory Analysis**: Multiple visualization types and statistical tests
- ✅ **Machine Learning**: Linear Regression and Random Forest models
- ✅ **Web Interface**: Interactive Streamlit application
- ✅ **Reporting**: Generate markdown reports with findings
- ✅ **Validation**: Input validation and error handling
- ✅ **Documentation**: Comprehensive README and academic report

---

## Troubleshooting

### Common Issues

1. **Module not found errors:**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check that you're in the correct directory

2. **Streamlit command not found:**
   - Use `python -m streamlit run app.py` instead of `streamlit run app.py`

3. **Dataset validation errors:**
   - Ensure your CSV has all required columns
   - Check that skill columns contain values between 1 and 5

---

## License

This project is part of a data science course/portfolio project.

---

**Enjoy analyzing communication skills data! 📊**

