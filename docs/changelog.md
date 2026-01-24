# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

## [0.2.0] - 2026-01-24

### Added
- **Infrastructure Setup** (`scripts/setup/01_infrastructure.sql`)
  - Database `COCO_MORTGAGE_LENDING_ML` with schemas: RAW, FEATURES, MODELS, PREDICTIONS
  - Warehouses: `COCO_ML_WH_S` (Small), `COCO_ML_WH_M` (Medium)
  - Internal stages and file formats for data loading
  - Prediction output table with SHAP explanation columns

- **Data Ingestion Pipeline** (`notebooks/01_data_ingestion.ipynb`)
  - CSV extraction and upload to Snowflake stage
  - COPY INTO for bulk data loading
  - Data quality validation with profile reporting

- **Feature Engineering** (`notebooks/02_feature_engineering.ipynb`, `src/features.py`)
  - Derived features: LOAN_TO_INCOME_RATIO, INCOME_AVAILABLE_FLAG
  - Temporal features: APPLICATION_MONTH, DAY_OF_WEEK, QUARTER
  - Feature Store integration with Entity and Feature View definitions

- **Model Training Pipeline** (`notebooks/03_model_training.ipynb`, `src/model.py`, `scripts/train_model.py`)
  - XGBoost classifier with class imbalance handling (scale_pos_weight)
  - Stratified train/test split (80/20)
  - SHAP explainability with TreeExplainer
  - Snowflake Model Registry integration

- **Data Quality Utilities** (`src/data_quality.py`)
  - DataQualityChecker class for validation
  - Null checks, duplicate detection, value range validation
  - Mortgage-specific validation rules

- **Project Configuration**
  - `.env.example` template for Snowflake connection parameters
  - `.gitignore` for Python, Jupyter, and sensitive files
  - Updated README with Snow CLI setup instructions

### Changed
- Updated `docs/project_status.md` to reflect MVP completion (Phases 1-3)
- Updated `docs/architecture.md` with actual Snowflake object names (COCO_ prefix)

### Model Results (Baseline v1)
- **AUC-ROC**: 0.7566 (target: 0.85)
- **Recall (Deny)**: 0.7199 (target: 0.65) ✓
- **Precision (Deny)**: 0.3670 (target: 0.70)
- Top SHAP features: LOAN_PURPOSE_NAME_Home purchase, LOAN_TO_INCOME_RATIO, LOAN_AMOUNT_000S

## [0.1.0] - 2026-01-24

### Added
- Initial project setup with Product Requirements Specification (PRD)
- Comprehensive PRD document (`docs/PRD_Mortgage_Lending_Prediction.md`) including:
  - Executive summary and business justification
  - Problem statement with baseline metrics framework
  - Target user personas and user stories for Loan Officers
  - 27 functional requirements covering data ingestion, feature engineering, model training, deployment, explainability, monitoring, and fairness
  - Snowflake ML architecture using Feature Store, Model Registry, ML Observability, and Model Serving
  - Data requirements based on 369K mortgage lending records
  - Feature engineering specifications with data leakage warnings
  - Non-functional requirements (performance, availability, security)
  - 5-phase project roadmap with detailed deliverables
  - 16 acceptance tests including fairness criteria
  - Risk assessment and mitigation strategies
  - Dependencies and prerequisites documentation
  - Sample code for XGBoost training with SHAP explainability
- Demo dataset (`data/MORTGAGE_LENDING_DEMO_DATA.csv.zip`) with 369,245 NY mortgage applications

### Technical Decisions
- Selected XGBoost (OSS) as primary model framework via Snowpark ML
- SHAP-based explanations marked as Must Have requirement
- Snowflake Experiment Tracking for ML experiment management
- Full Snowflake ML stack: Feature Store + Model Registry + Observability + Serving
