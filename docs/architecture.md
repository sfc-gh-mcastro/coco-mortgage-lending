# Architecture Overview

## Mortgage Lending Prediction System - Snowflake ML

This document describes the high-level architecture of the Mortgage Lending Prediction System built on Snowflake ML.

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐               │
│   │   CSV Data   │────▶│   Snowflake  │────▶│  RAW Schema  │               │
│   │   (Source)   │     │    Stage     │     │   (Tables)   │               │
│   └──────────────┘     └──────────────┘     └──────────────┘               │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FEATURE LAYER                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌────────────────────────────────────────────────────────────────────┐   │
│   │                    Snowflake Feature Store                          │   │
│   │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐    │   │
│   │  │  Loan Features  │  │ Applicant Feat. │  │  County Features │    │   │
│   │  │  (Base)         │  │ (Derived)       │  │  (Aggregated)    │    │   │
│   │  └─────────────────┘  └─────────────────┘  └─────────────────┘    │   │
│   └────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            MODEL LAYER                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐   │
│   │  Model Training  │────▶│  Model Registry  │────▶│  Model Serving   │   │
│   │  (XGBoost OSS)   │     │  (Versioning)    │     │  (Inference)     │   │
│   │  + Experiment    │     │                  │     │                  │   │
│   │    Tracking      │     │                  │     │                  │   │
│   └──────────────────┘     └──────────────────┘     └──────────────────┘   │
│                                                              │              │
│   ┌──────────────────┐                                       │              │
│   │  SHAP Explainer  │◀──────────────────────────────────────┘              │
│   │  (Must Have)     │                                                      │
│   └──────────────────┘                                                      │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         APPLICATION LAYER (Future)                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐   │
│   │  Streamlit App   │     │   SQL Queries    │     │  HTTP Endpoint   │   │
│   │  (Loan Officers) │     │   (Batch)        │     │  (Real-time)     │   │
│   └──────────────────┘     └──────────────────┘     └──────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        OBSERVABILITY LAYER                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐   │
│   │  Performance     │     │   Data Drift     │     │    Alerting      │   │
│   │  Monitoring      │     │   Detection      │     │                  │   │
│   └──────────────────┘     └──────────────────┘     └──────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Snowflake Objects

| Object Type | Name | Purpose |
|-------------|------|---------|
| Database | `COCO_MORTGAGE_LENDING_ML` | Main database for all ML artifacts |
| Schema | `RAW` | Raw ingested data |
| Schema | `FEATURES` | Feature Store schema |
| Schema | `MODELS` | Model Registry schema |
| Schema | `PREDICTIONS` | Inference results and logs |
| Schema | `OBSERVABILITY` | ML monitoring, drift detection, and alerting |
| Warehouse | `COCO_ML_WH_S` | Small warehouse for development |
| Warehouse | `COCO_ML_WH_M` | Medium warehouse for training |
| Stage | `RAW.DATA_STAGE` | Internal stage for CSV uploads |
| Stage | `MODELS.MODEL_ARTIFACTS` | Model preprocessor storage |
| Table | `RAW.MORTGAGE_APPLICATIONS_RAW` | Source data (369K records) |
| Table | `FEATURES.MORTGAGE_FEATURES` | Engineered features |
| Table | `PREDICTIONS.MORTGAGE_PREDICTIONS` | Prediction outputs with SHAP |
| Table | `OBSERVABILITY.MODEL_PERFORMANCE_METRICS` | Performance metric history |
| Table | `OBSERVABILITY.DATA_DRIFT_METRICS` | Drift detection results |
| Table | `OBSERVABILITY.PREDICTION_LOG` | Prediction log with input features |
| Table | `OBSERVABILITY.ALERT_HISTORY` | Alert tracking and resolution |
| Table | `OBSERVABILITY.RETRAINING_LOG` | Retraining event history |
| Table | `OBSERVABILITY.MONITORING_CONFIG` | Configurable thresholds |
| Model | `MODELS.MORTGAGE_LENDING_XGBOOST` | Registered XGBoost model |

## Data Flow

1. **Ingestion**: CSV data → Snowflake Stage → RAW tables
2. **Feature Engineering**: RAW tables → Feature Store (base + derived + aggregated features)
3. **Training**: Feature Store → XGBoost model → Model Registry
4. **Inference**: New data → Feature Store → Model → Predictions table
5. **Monitoring**: Predictions → Observability → Alerts

## Key Technologies

| Component | Technology |
|-----------|------------|
| ML Framework | XGBoost (OSS), LightGBM, scikit-learn |
| Feature Store | Snowflake Feature Store |
| Model Registry | Snowflake Model Registry |
| Explainability | SHAP |
| Experiment Tracking | Snowflake Experiment Tracking |
| Application | Streamlit in Snowflake |
| Observability | Snowflake ML Observability |

## Security & Access Control

| Role | Access Level |
|------|--------------|
| `ML_ADMIN` | Full access to all ML objects |
| `ML_ENGINEER` | Create/modify features, train models |
| `ML_ANALYST` | Read features, run inference |
| `LOAN_OFFICER` | Execute predictions via Streamlit app |

## Related Documents

- [Product Requirements Specification](./PRD_Mortgage_Lending_Prediction.md)
- [Project Status](./project_status.md)
- [Changelog](./changelog.md)
