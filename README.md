# Mortgage Lending Prediction ML

A machine learning system for predicting mortgage loan approval/denial using Snowflake ML infrastructure.

## Overview

This project implements an end-to-end ML pipeline for mortgage lending predictions using:
- **Snowflake Feature Store** for feature management
- **Snowflake Model Registry** for model versioning
- **XGBoost** for classification with class imbalance handling
- **SHAP** for model explainability

## Project Structure

```
coco-mortgage-lending/
├── data/
│   └── MORTGAGE_LENDING_DEMO_DATA.csv.zip    # Demo dataset (369K records)
├── docs/
│   ├── PRD_Mortgage_Lending_Prediction.md    # Product requirements
│   ├── architecture.md                       # System architecture
│   ├── changelog.md                          # Version history
│   └── project_status.md                     # Project tracking
├── scripts/
│   └── setup/
│       └── 01_infrastructure.sql             # Snowflake DDL
├── notebooks/
│   ├── 01_data_ingestion.ipynb              # Data loading pipeline
│   ├── 02_feature_engineering.ipynb         # Feature Store setup
│   └── 03_model_training.ipynb              # Model training & registry
└── src/
    ├── data_quality.py                       # Data validation utilities
    ├── features.py                           # Feature engineering
    └── model.py                              # ML model utilities
```

## Prerequisites

- Python 3.10+
- [Snowflake CLI (snow)](https://docs.snowflake.com/en/developer-guide/snowflake-cli-v2/index)
- Snowflake account with appropriate permissions
- A connection configured in Snow CLI (see `~/.snowflake/connections.toml`)

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/sfc-gh-mcastro/coco-mortgage-lending.git
cd coco-mortgage-lending
```

### 2. Configure Environment Variables

Create a `.env` file in the project root with your Snowflake connection parameters:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
# Snowflake Connection Parameters
SNOWFLAKE_ACCOUNT=<your_account>
SNOWFLAKE_USER=<your_username>
SNOWFLAKE_PASSWORD=<your_password>
SNOWFLAKE_ROLE=<your_role>
SNOWFLAKE_WAREHOUSE=COCO_ML_WH_S
SNOWFLAKE_DATABASE=COCO_MORTGAGE_LENDING_ML
SNOWFLAKE_SCHEMA=RAW

# Snow CLI Connection Name
SNOW_CONNECTION=<your_connection_name>
```

### 3. Run Infrastructure Setup

Execute the infrastructure SQL script using Snow CLI:

```bash
# Using Snow CLI with your connection name
snow sql -c <your_connection> -f scripts/setup/01_infrastructure.sql
```

This creates:
- Database: `COCO_MORTGAGE_LENDING_ML`
- Schemas: `RAW`, `FEATURES`, `MODELS`, `PREDICTIONS`
- Warehouses: `COCO_ML_WH_S` (Small), `COCO_ML_WH_M` (Medium)
- Stages and file formats for data loading

### 4. Upload Data to Snowflake

```bash
# Extract the demo data
unzip data/MORTGAGE_LENDING_DEMO_DATA.csv.zip -d data/

# Upload to Snowflake stage
snow sql -c <your_connection> -q "PUT file://$(pwd)/data/MORTGAGE_LENDING_DEMO_DATA.csv @COCO_MORTGAGE_LENDING_ML.RAW.DATA_STAGE AUTO_COMPRESS=TRUE OVERWRITE=TRUE"

# Load data into table
snow sql -c <your_connection> -q "
COPY INTO COCO_MORTGAGE_LENDING_ML.RAW.MORTGAGE_APPLICATIONS_RAW (
    LOAN_ID, TS, LOAN_TYPE_NAME, LOAN_PURPOSE_NAME,
    APPLICANT_INCOME_000S, LOAN_AMOUNT_000S, COUNTY_NAME,
    MORTGAGERESPONSE, _SOURCE_FILE
)
FROM (
    SELECT \$1::NUMBER, \$2::TIMESTAMP_NTZ, \$3::VARCHAR, \$4::VARCHAR,
           \$5::NUMBER(10,2), \$6::NUMBER(10,2), \$7::VARCHAR, \$8::VARCHAR,
           METADATA\$FILENAME
    FROM @COCO_MORTGAGE_LENDING_ML.RAW.DATA_STAGE
)
FILE_FORMAT = (FORMAT_NAME = 'COCO_MORTGAGE_LENDING_ML.RAW.CSV_FORMAT')
"
```

### 5. Install Python Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install snowflake-snowpark-python snowflake-ml-python xgboost shap pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 6. Run Notebooks

Run the notebooks in sequence:

```bash
# Start Jupyter
jupyter notebook

# Execute in order:
# 1. notebooks/01_data_ingestion.ipynb
# 2. notebooks/02_feature_engineering.ipynb
# 3. notebooks/03_model_training.ipynb
```

## Quick Start (All-in-One)

```bash
# 1. Setup infrastructure
snow sql -c <your_connection> -f scripts/setup/01_infrastructure.sql

# 2. Extract and load data
unzip -o data/MORTGAGE_LENDING_DEMO_DATA.csv.zip -d data/
snow sql -c <your_connection> -q "PUT file://$(pwd)/data/MORTGAGE_LENDING_DEMO_DATA.csv @COCO_MORTGAGE_LENDING_ML.RAW.DATA_STAGE AUTO_COMPRESS=TRUE OVERWRITE=TRUE"

# 3. Verify data loaded
snow sql -c <your_connection> -q "SELECT COUNT(*) FROM COCO_MORTGAGE_LENDING_ML.RAW.MORTGAGE_APPLICATIONS_RAW"
```

## Data Summary

| Metric | Value |
|--------|-------|
| Total Records | 369,245 |
| Approved (1) | 289,544 (78.42%) |
| Denied (0) | 79,701 (21.58%) |
| Features | 7 base + 5 derived |

## Model Performance Targets

| Metric | Target |
|--------|--------|
| AUC-ROC | >= 0.85 |
| Precision (Deny) | >= 0.70 |
| Recall (Deny) | >= 0.65 |

## Model Versions

| Version | Approach | Script |
|---------|----------|--------|
| v1 | Baseline XGBoost | `scripts/train_model.py` |
| v2_threshold | Optimized decision threshold | `scripts/train_model_v2_threshold.py` |
| v3_features | Enhanced county features | `scripts/train_model_v3_features.py` |
| v4_tuned | Hyperparameter tuning + Experiment Tracking | `scripts/train_model_v4_tuned.py` |
| v5_ensemble | All improvements combined | `scripts/train_model_v5_ensemble.py` |

### Training Model Versions

```bash
# First, create enhanced features (required for v3 and v5)
snow sql -c <your_connection> -f scripts/setup/02_county_features.sql

# Train individual model versions
python scripts/train_model_v2_threshold.py    # Threshold optimization
python scripts/train_model_v3_features.py     # Enhanced features
python scripts/train_model_v4_tuned.py        # HPO with experiment tracking
python scripts/train_model_v5_ensemble.py     # Full ensemble
```

### View Experiments in Snowsight

Navigate to **AI & ML → Experiments** to compare model runs and metrics.

## Snowflake Objects

| Object Type | Name |
|-------------|------|
| Database | `COCO_MORTGAGE_LENDING_ML` |
| Schemas | `RAW`, `FEATURES`, `MODELS`, `PREDICTIONS` |
| Warehouses | `COCO_ML_WH_S`, `COCO_ML_WH_M` |
| Raw Table | `RAW.MORTGAGE_APPLICATIONS_RAW` |
| Predictions | `PREDICTIONS.MORTGAGE_PREDICTIONS` |

## Documentation

- [Product Requirements (PRD)](docs/PRD_Mortgage_Lending_Prediction.md)
- [Architecture](docs/architecture.md)
- [Project Status](docs/project_status.md)
- [Changelog](docs/changelog.md)

## License

Internal use only - Demo/POC
