# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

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
