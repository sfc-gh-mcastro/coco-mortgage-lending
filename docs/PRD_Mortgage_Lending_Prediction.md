# Product Requirements Specification
## Mortgage Lending Prediction System using Snowflake ML

| Document Version | 1.0 |
|------------------|-----|
| Status | Draft |
| Author | ML Engineering Team |
| Last Updated | January 2026 |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Goals](#2-problem-statement--goals)
3. [Target Users](#3-target-users)
4. [Functional Requirements](#4-functional-requirements)
5. [Snowflake ML Architecture](#5-snowflake-ml-architecture)
6. [Data Requirements](#6-data-requirements)
7. [Feature Engineering Specifications](#7-feature-engineering-specifications)
8. [Technical Architecture](#8-technical-architecture)
9. [Project Phases](#9-project-phases)
10. [Success Criteria & Acceptance Tests](#10-success-criteria--acceptance-tests)
11. [Risks & Mitigations](#11-risks--mitigations)
12. [Dependencies & Prerequisites](#12-dependencies--prerequisites)
13. [Appendix](#13-appendix)

---

## 1. Executive Summary

### 1.1 Project Overview

This document outlines the requirements for building a **Mortgage Lending Prediction System** using Snowflake ML. The system will predict loan approval decisions (approve/deny) based on applicant and loan characteristics, enabling loan officers to make faster, more consistent decisions.

### 1.2 Business Justification

- **Efficiency**: Reduce manual loan review time by providing ML-based recommendations
- **Consistency**: Ensure uniform decision-making criteria across all applications
- **Scalability**: Process high volumes of loan applications without proportional staffing increases
- **Insights**: Provide explainable predictions to support loan officer decisions

### 1.3 Scope

| In Scope | Out of Scope |
|----------|--------------|
| Binary classification (Approve/Deny) | Credit score integration |
| Batch and real-time predictions | Document verification |
| Model explainability | Fraud detection |
| Snowflake ML full stack implementation | External API integrations (Phase 5) |

---

## 2. Problem Statement & Goals

### 2.1 Current State Challenges

1. **Manual Review Bottleneck**: Loan officers manually review each application, leading to delays
2. **Inconsistent Decisions**: Different loan officers may reach different conclusions on similar applications
3. **Limited Scalability**: Processing capacity is directly tied to staffing levels
4. **Lack of Data-Driven Insights**: Historical patterns are not systematically leveraged

### 2.2 Baseline Metrics (Current State)

| Metric | Current Value | Notes |
|--------|---------------|-------|
| Average Review Time per Application | TBD | To be measured before implementation |
| Approval Rate Variance (across officers) | TBD | Measure consistency |
| Daily Processing Capacity | TBD | Applications per loan officer |
| Decision Turnaround Time | TBD | Application to decision |

> **Note**: Baseline metrics should be captured before Phase 1 begins to enable ROI measurement.

### 2.3 Target Outcomes

| Outcome | Description |
|---------|-------------|
| Automated Recommendations | ML model provides approve/deny recommendation with confidence score |
| Decision Support | Explainability features show key factors influencing each prediction |
| Operational Efficiency | Reduce average review time per application |
| Audit Trail | Complete logging of predictions and model versions for compliance |

### 2.5 Expected Business Impact

| Impact Area | Expected Improvement | Measurement |
|-------------|---------------------|-------------|
| Processing Efficiency | 30-50% reduction in review time | Time tracking |
| Decision Consistency | < 5% variance in similar applications | Statistical analysis |
| Scalability | 2-3x increase in daily capacity | Volume metrics |
| Applicant Experience | Faster turnaround time | Customer feedback |

### 2.6 Success Metrics (KPIs)

| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| Model Accuracy | >= 85% | Test set evaluation |
| Precision (Deny class) | >= 80% | Minimize false denials |
| Recall (Deny class) | >= 75% | Capture actual denials |
| AUC-ROC | >= 0.85 | Model discrimination ability |
| Prediction Latency (Batch) | < 5 seconds per 1000 records | Performance testing |
| Prediction Latency (Real-time) | < 200ms per record | API response time |

---

## 3. Target Users

### 3.1 Primary Users: Loan Officers

| Attribute | Description |
|-----------|-------------|
| Role | Review and process mortgage applications |
| Technical Level | Business user (non-technical) |
| Primary Need | Quick, reliable loan recommendations with explanations |
| Usage Frequency | Daily, multiple applications per day |

### 3.2 User Personas

**Persona: Sarah - Senior Loan Officer**
- 10+ years experience in mortgage lending
- Processes 20-30 applications per day
- Values: Accuracy, speed, clear explanations
- Pain Points: Repetitive manual review, inconsistent historical decisions
- Goal: Use ML predictions to streamline review while maintaining final decision authority

### 3.3 User Stories

| ID | As a... | I want to... | So that... |
|----|---------|--------------|------------|
| US-01 | Loan Officer | See a prediction (Approve/Deny) for each application | I can prioritize my review queue |
| US-02 | Loan Officer | View the top factors driving each prediction | I can explain decisions to applicants |
| US-03 | Loan Officer | Filter applications by prediction confidence | I can focus on borderline cases |
| US-04 | Loan Officer | Access historical prediction accuracy | I can trust the model's recommendations |

---

## 4. Functional Requirements

### 4.1 Data Ingestion

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | System shall ingest loan application data from CSV files | Must Have |
| FR-02 | System shall load data into Snowflake staging tables | Must Have |
| FR-03 | System shall validate data quality before processing | Must Have |
| FR-04 | System shall handle missing values according to defined rules | Must Have |

### 4.2 Feature Engineering

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-05 | System shall compute derived features (e.g., Loan-to-Income ratio) | Must Have |
| FR-06 | System shall encode categorical variables | Must Have |
| FR-07 | System shall store features in Snowflake Feature Store | Must Have |
| FR-08 | System shall support feature versioning | Should Have |

### 4.3 Model Training

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-09 | System shall train classification models using open source frameworks (XGBoost, LightGBM, scikit-learn) via Snowpark ML | Must Have |
| FR-10 | System shall evaluate models using standard metrics | Must Have |
| FR-11 | System shall support hyperparameter tuning | Should Have |
| FR-12 | System shall log training experiments using Snowflake Experiment Tracking | Should Have |

### 4.4 Model Deployment

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-13 | System shall register models in Snowflake Model Registry | Must Have |
| FR-14 | System shall support model versioning | Must Have |
| FR-15 | System shall enable batch inference via SQL | Must Have |
| FR-16 | System shall enable real-time inference via API (Future) | Nice to Have |

### 4.5 Prediction & Explainability

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-17 | System shall output binary prediction (0=Deny, 1=Approve) | Must Have |
| FR-18 | System shall output prediction probability/confidence | Must Have |
| FR-19 | System shall provide feature importance for each prediction | Should Have |
| FR-20 | System shall support SHAP-based explanations for individual predictions | Must Have |

### 4.6 Monitoring & Observability

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-21 | System shall track model performance over time | Must Have |
| FR-22 | System shall detect data drift | Should Have |
| FR-23 | System shall alert on performance degradation | Should Have |
| FR-24 | System shall log all predictions with timestamps | Must Have |

### 4.7 Fairness & Bias

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-25 | System shall evaluate model fairness metrics across geographic regions (counties) | Must Have |
| FR-26 | System shall flag predictions where confidence is low or potential bias indicators are detected | Should Have |
| FR-27 | System shall provide approval rate analysis by county to detect disparate impact | Must Have |

---

## 5. Snowflake ML Architecture

### 5.1 Component Overview

```
+------------------+     +------------------+     +------------------+
|                  |     |                  |     |                  |
|  Data Sources    |---->|  Feature Store   |---->|  Model Training  |
|  (CSV/Tables)    |     |                  |     |  (Snowpark ML)   |
|                  |     |                  |     |                  |
+------------------+     +------------------+     +--------+---------+
                                                          |
                                                          v
+------------------+     +------------------+     +------------------+
|                  |     |                  |     |                  |
|  Streamlit App   |<----|  Model Serving   |<----|  Model Registry  |
|  (Future)        |     |  (Inference)     |     |                  |
|                  |     |                  |     |                  |
+------------------+     +------------------+     +------------------+
                                |
                                v
                         +------------------+
                         |                  |
                         | ML Observability |
                         |                  |
                         +------------------+
```

### 5.2 Feature Store

**Purpose**: Centralized repository for ML features with automated refresh and governance.

| Capability | Implementation |
|------------|----------------|
| Feature Definition | Python API via `snowflake.ml.feature_store` |
| Feature Refresh | Automated via Snowflake Tasks (batch) |
| Feature Serving | Point-in-time correct retrieval for training/inference |
| Feature Discovery | Snowsight UI for browsing available features |

**Planned Feature Views**:
- `LOAN_APPLICATION_FEATURES`: Base application features
- `APPLICANT_DERIVED_FEATURES`: Computed ratios and aggregations
- `COUNTY_RISK_FEATURES`: County-level statistics

### 5.3 Model Registry

**Purpose**: Version control, governance, and deployment of ML models.

| Capability | Implementation |
|------------|----------------|
| Model Logging | `registry.log_model()` |
| Model Versioning | Automatic version tracking |
| Model Metadata | Store training parameters, metrics, lineage |
| Model Deployment | Deploy for batch or real-time inference |

### 5.4 ML Observability

**Purpose**: Monitor model performance and detect drift.

| Capability | Implementation |
|------------|----------------|
| Performance Monitoring | Track accuracy, precision, recall over time |
| Data Drift Detection | Compare feature distributions vs. baseline |
| Prediction Logging | Store all predictions with inputs |
| Alerting | Snowflake Alerts on metric thresholds |

#### 5.4.1 Drift Monitoring Configuration

**Features to Monitor**:
| Feature | Drift Detection Method | Threshold |
|---------|----------------------|-----------|
| LOAN_AMOUNT_000S | Population Stability Index (PSI) | PSI > 0.2 |
| APPLICANT_INCOME_000S | Population Stability Index (PSI) | PSI > 0.2 |
| LOAN_TO_INCOME_RATIO | Kolmogorov-Smirnov test | p-value < 0.05 |
| LOAN_TYPE distribution | Chi-squared test | p-value < 0.05 |
| COUNTY distribution | Chi-squared test | p-value < 0.05 |

**Performance Thresholds**:
| Metric | Warning Threshold | Critical Threshold | Action |
|--------|-------------------|-------------------|--------|
| AUC-ROC | < 0.82 | < 0.78 | Alert / Retrain |
| Accuracy | < 0.82 | < 0.78 | Alert / Retrain |
| Prediction Volume Anomaly | +/- 50% vs. baseline | +/- 100% vs. baseline | Investigate |

**Retraining Triggers**:
- Critical threshold breach on any performance metric
- PSI > 0.25 on any numerical feature
- 90 days since last model training (scheduled refresh)

### 5.5 Model Serving

**Purpose**: Execute predictions in batch or real-time.

| Mode | Implementation | Use Case |
|------|----------------|----------|
| Batch Inference | SQL via Model Registry | Nightly scoring of applications |
| Real-time Inference | UDF / HTTP Endpoint | Individual application scoring |

---

## 6. Data Requirements

### 6.1 Source Data Schema

**Table**: `MORTGAGE_LENDING_DEMO_DATA`

| Column | Data Type | Description | Nullable |
|--------|-----------|-------------|----------|
| LOAN_ID | INTEGER | Unique loan application identifier | No |
| TS | TIMESTAMP | Application timestamp | No |
| LOAN_TYPE_NAME | VARCHAR | Loan type (Conventional, FHA-insured, VA-guaranteed, FSA/RHS-guaranteed) | No |
| LOAN_PURPOSE_NAME | VARCHAR | Purpose (Home purchase, Refinancing, Home improvement) | No |
| APPLICANT_INCOME_000S | FLOAT | Applicant income in thousands | Yes |
| LOAN_AMOUNT_000S | FLOAT | Loan amount in thousands | No |
| COUNTY_NAME | VARCHAR | NY county name | No |
| MORTGAGERESPONSE | INTEGER | Target variable (1=Approved, 0=Denied) | No |

### 6.2 Data Statistics

| Metric | Value |
|--------|-------|
| Total Records | 369,245 |
| Approved (1) | 289,544 (78.4%) |
| Denied (0) | 79,701 (21.6%) |
| Date Range | January 2024 - November 2024 |
| Unique Counties | 62 (New York State) |

### 6.3 Data Quality Requirements

| Check | Rule | Action on Failure |
|-------|------|-------------------|
| Null Check | LOAN_ID, LOAN_AMOUNT_000S must not be null | Reject record |
| Range Check | LOAN_AMOUNT_000S > 0 | Flag for review |
| Categorical Check | LOAN_TYPE_NAME in allowed values | Map to 'Unknown' |
| Duplicate Check | LOAN_ID must be unique | Keep most recent |

### 6.4 Missing Value Analysis

| Column | Missing Count | Missing % | Handling Strategy |
|--------|---------------|-----------|-------------------|
| APPLICANT_INCOME_000S | ~15,000 | ~4% | Impute with median by LOAN_TYPE |

---

## 7. Feature Engineering Specifications

### 7.1 Base Features (Direct from Source)

| Feature | Source Column | Transformation |
|---------|---------------|----------------|
| LOAN_TYPE | LOAN_TYPE_NAME | One-hot encoding |
| LOAN_PURPOSE | LOAN_PURPOSE_NAME | One-hot encoding |
| LOAN_AMOUNT | LOAN_AMOUNT_000S | Standardization |
| APPLICANT_INCOME | APPLICANT_INCOME_000S | Standardization + Imputation |
| COUNTY | COUNTY_NAME | Target encoding or embedding |

### 7.2 Derived Features

| Feature | Formula | Rationale |
|---------|---------|-----------|
| LOAN_TO_INCOME_RATIO | LOAN_AMOUNT_000S / APPLICANT_INCOME_000S | Key affordability metric |
| INCOME_AVAILABLE | 1 if APPLICANT_INCOME_000S is not null, else 0 | Missing indicator |
| APPLICATION_MONTH | EXTRACT(MONTH FROM TS) | Seasonality capture |
| APPLICATION_DAY_OF_WEEK | EXTRACT(DOW FROM TS) | Day patterns |

### 7.3 Aggregated Features (County-Level)

> **WARNING - Data Leakage Risk**: County-level aggregates that include the target variable (e.g., `COUNTY_APPROVAL_RATE`) must be computed **only on training data** and applied to validation/test sets. Using global aggregates would leak future information into the model. Implement temporal splits where aggregates are computed on data prior to the prediction date.

| Feature | Aggregation | Description |
|---------|-------------|-------------|
| COUNTY_APPROVAL_RATE | AVG(MORTGAGERESPONSE) by COUNTY | Historical approval rate (training data only) |
| COUNTY_AVG_LOAN | AVG(LOAN_AMOUNT_000S) by COUNTY | Average loan size |
| COUNTY_AVG_INCOME | AVG(APPLICANT_INCOME_000S) by COUNTY | Average income |
| COUNTY_APPLICATION_COUNT | COUNT(*) by COUNTY | Volume indicator |

**Implementation Notes**:
- Use temporal cross-validation with expanding window
- Compute county aggregates using only data before each prediction timestamp
- Consider using Feature Store's point-in-time join capability for correct feature retrieval

### 7.4 Feature Store Schema

```sql
-- Feature View: loan_application_features
CREATE OR REPLACE VIEW FEATURE_STORE.LOAN_APPLICATION_FEATURES AS
SELECT
    LOAN_ID,
    TS AS EVENT_TIMESTAMP,
    LOAN_TYPE_NAME,
    LOAN_PURPOSE_NAME,
    APPLICANT_INCOME_000S,
    LOAN_AMOUNT_000S,
    COUNTY_NAME,
    -- Derived features
    LOAN_AMOUNT_000S / NULLIF(APPLICANT_INCOME_000S, 0) AS LOAN_TO_INCOME_RATIO,
    IFF(APPLICANT_INCOME_000S IS NOT NULL, 1, 0) AS INCOME_AVAILABLE,
    EXTRACT(MONTH FROM TS) AS APPLICATION_MONTH
FROM RAW.MORTGAGE_APPLICATIONS;
```

---

## 8. Technical Architecture

### 8.1 Snowflake Objects

| Object Type | Name | Purpose |
|-------------|------|---------|
| Database | MORTGAGE_LENDING_ML | Main database for ML artifacts |
| Schema | RAW | Raw ingested data |
| Schema | FEATURES | Feature Store schema |
| Schema | MODELS | Model Registry schema |
| Schema | PREDICTIONS | Inference results |
| Warehouse | ML_WH_S | Small warehouse for development |
| Warehouse | ML_WH_M | Medium warehouse for training |

### 8.2 Compute Requirements

| Workload | Warehouse Size | Estimated Duration |
|----------|----------------|-------------------|
| Data Ingestion | Small | 5-10 minutes |
| Feature Engineering | Small | 10-15 minutes |
| Model Training | Medium | 15-30 minutes |
| Batch Inference | Small | 5-10 minutes |

### 8.3 Security & Access Control

| Role | Permissions |
|------|-------------|
| ML_ADMIN | Full access to all ML objects |
| ML_ENGINEER | Create/modify features, train models |
| ML_ANALYST | Read features, run inference |
| LOAN_OFFICER | Execute predictions via Streamlit app |

### 8.4 Integration Points

| System | Integration Method | Direction |
|--------|-------------------|-----------|
| Source Data | Snowflake Stage + COPY INTO | Inbound |
| Feature Store | Snowflake ML Python API | Internal |
| Model Registry | Snowflake ML Python API | Internal |
| Streamlit App | Snowflake Connector | Outbound |

### 8.5 Non-Functional Requirements

#### 8.5.1 Performance

| Requirement | Specification |
|-------------|---------------|
| Batch Inference Throughput | >= 1000 records per 5 seconds |
| Real-time Inference Latency | < 200ms p95 |
| Concurrent Users (Streamlit) | Up to 50 simultaneous users |
| Data Ingestion | Full dataset (370K records) < 15 minutes |

#### 8.5.2 Availability & Reliability

| Requirement | Specification |
|-------------|---------------|
| Batch Job SLA | 99% success rate for scheduled jobs |
| Streamlit App Availability | 99.5% uptime during business hours |
| Recovery Time Objective (RTO) | < 4 hours |
| Recovery Point Objective (RPO) | < 1 hour (prediction logs) |

#### 8.5.3 Data Management

| Requirement | Specification |
|-------------|---------------|
| Prediction Log Retention | 7 years (regulatory compliance) |
| Model Artifact Retention | All versions retained indefinitely |
| Training Data Retention | 3 years minimum |
| Backup Frequency | Daily incremental, weekly full |

#### 8.5.4 Security

| Requirement | Specification |
|-------------|---------------|
| Data Encryption | At rest and in transit (TLS 1.2+) |
| Access Audit | All data access logged |
| PII Handling | Income data treated as sensitive |
| Role-Based Access | Principle of least privilege |

---

## 9. Project Phases

### Phase 1: Data Loading & Feature Store Setup

**Objective**: Establish data foundation and feature engineering pipeline.

| Deliverable | Description |
|-------------|-------------|
| D1.1 | Snowflake database and schema setup |
| D1.2 | Data ingestion pipeline (CSV to Snowflake) |
| D1.3 | Data quality validation scripts |
| D1.4 | Feature Store configuration |
| D1.5 | Base and derived feature definitions |

**Exit Criteria**:
- Data loaded and validated in Snowflake
- Features accessible via Feature Store API
- Data quality report generated

---

### Phase 2: Model Training with Snowpark ML

**Objective**: Develop and evaluate classification model.

| Deliverable | Description |
|-------------|-------------|
| D2.1 | Training/validation/test split strategy |
| D2.2 | Baseline model (Logistic Regression) |
| D2.3 | Advanced model (XGBoost/LightGBM) |
| D2.4 | Hyperparameter tuning pipeline |
| D2.5 | Model evaluation report |

**Exit Criteria**:
- Model meets target metrics (AUC-ROC >= 0.85)
- Model comparison analysis complete
- Best model selected for deployment

---

### Phase 3: Model Registry Deployment

**Objective**: Deploy model for production inference.

| Deliverable | Description |
|-------------|-------------|
| D3.1 | Model logged to Model Registry |
| D3.2 | Model version tagged for production |
| D3.3 | Batch inference SQL procedure |
| D3.4 | Prediction output table with explanations |
| D3.5 | Inference pipeline automation (Tasks) |

**Exit Criteria**:
- Model deployed and callable via SQL
- Batch inference producing predictions
- Prediction logging operational

---

### Phase 4: Observability and Monitoring

**Objective**: Establish ongoing model monitoring.

| Deliverable | Description |
|-------------|-------------|
| D4.1 | Performance monitoring dashboard |
| D4.2 | Data drift detection pipeline |
| D4.3 | Alert configuration for degradation |
| D4.4 | Model retraining trigger criteria |
| D4.5 | Documentation and runbooks |

**Exit Criteria**:
- Monitoring dashboard operational
- Drift detection running on schedule
- Alerting tested and functional

---

### Phase 5: Model Consumption Interfaces (Future Work)

**Objective**: Enable user-friendly access to predictions.

| Deliverable | Description |
|-------------|-------------|
| D5.1 | SQL-based inference via Model Registry method invocation |
| D5.2 | Streamlit application for loan officers |
| D5.3 | HTTP endpoint for real-time predictions |
| D5.4 | REST API documentation |
| D5.5 | User acceptance testing |
| D5.6 | Error handling and graceful degradation |

#### SQL Inference

```sql
-- Score applications using Model Registry (correct syntax)
SELECT 
    na.LOAN_ID,
    MORTGAGE_LENDING_ML.MODELS.MORTGAGE_APPROVAL_MODEL!PREDICT(
        na.LOAN_TYPE_NAME,
        na.LOAN_PURPOSE_NAME,
        na.APPLICANT_INCOME_000S,
        na.LOAN_AMOUNT_000S,
        na.COUNTY_NAME
    ):PREDICTION AS PREDICTION,
    MORTGAGE_LENDING_ML.MODELS.MORTGAGE_APPROVAL_MODEL!PREDICT(
        na.LOAN_TYPE_NAME,
        na.LOAN_PURPOSE_NAME,
        na.APPLICANT_INCOME_000S,
        na.LOAN_AMOUNT_000S,
        na.COUNTY_NAME
    ):PROBABILITY AS CONFIDENCE
FROM NEW_APPLICATIONS na;
```

#### Streamlit Application Specifications

**Functional Requirements**:
| Feature | Description | Priority |
|---------|-------------|----------|
| Input Form | Loan officer enters application details via dropdown and text fields | Must Have |
| Prediction Display | Show Approve/Deny with confidence percentage and color coding | Must Have |
| SHAP Explanation Panel | Display top 5 factors with positive/negative contribution chart | Must Have |
| History View | Recent predictions with filtering and search | Should Have |
| Batch Upload | CSV upload for multiple applications | Nice to Have |

**UI/UX Requirements**:
| Requirement | Specification |
|-------------|---------------|
| Responsive Design | Support desktop (1920x1080) and tablet (1024x768) |
| Color Coding | Green for Approve, Red for Deny, Yellow for low confidence |
| Confidence Threshold | Flag predictions with confidence < 70% for manual review |
| Session Timeout | 30 minutes of inactivity |

**Error Handling**:
| Scenario | User Experience |
|----------|----------------|
| Model unavailable | Display friendly message, log error, allow retry |
| Invalid input | Inline validation with clear error messages |
| Timeout | Show loading indicator, auto-retry once, then display error |
| Missing required fields | Highlight missing fields, prevent submission |

#### HTTP Endpoint Specifications

| Attribute | Specification |
|-----------|--------------|
| Protocol | HTTPS (TLS 1.2+) |
| Base URL | `https://<account>.snowflakecomputing.com/api/v2/statements` |
| Authentication | Snowflake OAuth 2.0 or Key-Pair |
| Request Format | JSON |
| Response Format | JSON |
| Response Time | < 200ms p95 |
| Rate Limit | 100 requests/minute per user |
| Timeout | 30 seconds |

**Request Schema**:
```json
{
  "loan_type_name": "Conventional",
  "loan_purpose_name": "Home purchase",
  "applicant_income_000s": 150.0,
  "loan_amount_000s": 350.0,
  "county_name": "Suffolk County"
}
```

**Response Schema**:
```json
{
  "loan_id": "generated-uuid",
  "prediction": "APPROVE",
  "confidence": 0.87,
  "explanations": [
    {"feature": "LOAN_TO_INCOME_RATIO", "impact": -0.15, "direction": "negative"},
    {"feature": "LOAN_TYPE_Conventional", "impact": 0.23, "direction": "positive"},
    {"feature": "COUNTY_APPROVAL_RATE", "impact": 0.12, "direction": "positive"}
  ],
  "model_version": "v1",
  "timestamp": "2026-01-24T10:30:00Z"
}
```

**Error Response Schema**:
```json
{
  "error_code": "VALIDATION_ERROR",
  "message": "Invalid county name provided",
  "details": {"field": "county_name", "provided_value": "Unknown County"}
}
```

**Exit Criteria**:
- Streamlit app deployed and accessible to LOAN_OFFICER role
- HTTP endpoint functional with < 200ms p95 latency
- Error handling tested for all failure scenarios
- User documentation and training materials complete
- User acceptance testing passed with > 90% satisfaction

---

## 10. Success Criteria & Acceptance Tests

### 10.1 Model Performance Acceptance

| Test | Criteria | Pass/Fail |
|------|----------|-----------|
| AT-01 | Accuracy >= 85% on test set | |
| AT-02 | Precision (Deny) >= 80% | |
| AT-03 | Recall (Deny) >= 75% | |
| AT-04 | AUC-ROC >= 0.85 | |
| AT-05 | No significant performance drop across counties | |

### 10.2 System Performance Acceptance

| Test | Criteria | Pass/Fail |
|------|----------|-----------|
| AT-06 | Batch inference: 1000 records < 5 seconds | |
| AT-07 | Data ingestion: Full dataset < 15 minutes | |
| AT-08 | Feature refresh: Complete < 10 minutes | |

### 10.3 Functional Acceptance

| Test | Criteria | Pass/Fail |
|------|----------|-----------|
| AT-09 | Predictions logged with all required metadata | |
| AT-10 | Model Registry shows correct version history | |
| AT-11 | Feature Store returns point-in-time correct features | |
| AT-12 | Alerts trigger on simulated performance drop | |

### 10.4 Fairness & Bias Acceptance

| Test | Criteria | Pass/Fail |
|------|----------|-----------|
| AT-13 | Approval rate variance across top 10 counties < 15% absolute difference | |
| AT-14 | No single county has approval rate deviation > 20% from overall rate | |
| AT-15 | SHAP explanations available for 100% of predictions | |
| AT-16 | Fairness report generated and reviewed before production deployment | |

---

## 11. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Class imbalance (78/22 split) | High | Medium | Use stratified sampling, class weights, or SMOTE |
| Missing income data (~4%) | High | Low | Imputation strategy with missing indicator feature |
| Model drift over time | Medium | High | Implement drift detection, scheduled retraining |
| Limited feature set | Medium | Medium | Plan for feature enrichment in future phases |
| County-level bias | Medium | Medium | Evaluate fairness metrics per county |
| Geographic proxy discrimination | Medium | High | County features may correlate with protected characteristics; monitor disparate impact and consider removing if bias detected |
| Data leakage in county aggregates | Medium | High | Strict temporal separation; compute aggregates only on training data |
| Model produces unfair outcomes | Medium | High | Mandatory fairness review before deployment; ongoing monitoring of approval rates by county |

---

## 12. Dependencies & Prerequisites

### 12.1 Snowflake Requirements

| Component | Requirement | Notes |
|-----------|-------------|-------|
| Snowflake Edition | Enterprise or higher | Required for Model Registry and Feature Store |
| Snowpark ML | Enabled | Contact account team if not available |
| Python UDFs | Enabled | For custom inference functions |
| Snowflake Notebooks | Enabled | For development and experimentation |

### 12.2 Python Package Dependencies

```
# Core ML packages
snowflake-ml-python>=1.5.0
xgboost>=2.0.0
lightgbm>=4.0.0
scikit-learn>=1.3.0
shap>=0.43.0

# Data processing
pandas>=2.0.0
numpy>=1.24.0

# Visualization (for notebooks)
matplotlib>=3.7.0
seaborn>=0.12.0
```

### 12.3 Infrastructure Prerequisites

| Prerequisite | Description | Owner |
|--------------|-------------|-------|
| Snowflake Account | Production account with ML features enabled | Platform Team |
| Warehouses | ML_WH_S (Small), ML_WH_M (Medium) created | DBA |
| Roles | ML_ADMIN, ML_ENGINEER, ML_ANALYST, LOAN_OFFICER created | Security |
| Network Access | External access for pip packages (if needed) | Network Team |
| Storage | Stage for data ingestion configured | Data Engineering |

---

## 13. Appendix

### 13.1 Glossary

| Term | Definition |
|------|------------|
| Feature Store | Centralized repository for ML features |
| Model Registry | System for versioning and managing ML models |
| AUC-ROC | Area Under the Receiver Operating Characteristic Curve |
| SHAP | SHapley Additive exPlanations (model explainability) |
| LTV | Loan-to-Value ratio |
| Drift | Change in data distribution over time |
| PSI | Population Stability Index (drift metric) |
| Experiment Tracking | System for logging ML training runs and metrics |

### 13.2 Sample Training Code Structure

```python
# Model training pipeline with Snowflake ML
import xgboost as xgb
from snowflake.ml.registry import Registry
from snowflake.ml.feature_store import FeatureStore, Entity, FeatureView
from snowflake.ml._internal.snowpark_dataframe_utils import cast_snowpark_dataframe
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import shap

# 1. Connect to Feature Store
fs = FeatureStore(
    session=session, 
    database="MORTGAGE_LENDING_ML", 
    name="FEATURES"
)

# 2. Retrieve training data from Feature Store
training_df = fs.retrieve_feature_values(
    spine_df=spine_df,
    features=[loan_features, applicant_features, county_features]
).to_pandas()

# 3. Split data
X = training_df[feature_columns]
y = training_df["MORTGAGERESPONSE"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Train XGBoost model (OSS)
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=len(y_train[y_train==1]) / len(y_train[y_train==0]),  # Handle imbalance
    random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "auc_roc": roc_auc_score(y_test, y_prob),
    "precision_deny": precision_score(y_test, y_pred, pos_label=0),
    "recall_deny": recall_score(y_test, y_pred, pos_label=0)
}

# 6. Generate SHAP explanations
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 7. Register model in Snowflake Model Registry
registry = Registry(session=session, database_name="MORTGAGE_LENDING_ML", schema_name="MODELS")

model_ref = registry.log_model(
    model=model,
    model_name="MORTGAGE_APPROVAL_MODEL",
    version_name="v1",
    metrics=metrics,
    sample_input_data=X_train.head(10),
    comment="XGBoost classifier for mortgage approval prediction"
)

print(f"Model registered: {model_ref.model_name} version {model_ref.version_name}")
```

### 13.3 Sample Inference Code

```python
# Batch inference using registered model
from snowflake.ml.registry import Registry

# Load model from registry
registry = Registry(session=session, database_name="MORTGAGE_LENDING_ML", schema_name="MODELS")
model_ref = registry.get_model("MORTGAGE_APPROVAL_MODEL").version("v1")

# Run inference on new data
predictions_df = model_ref.run(
    new_applications_df,
    function_name="predict_proba"
)

# The output includes prediction probabilities
# predictions_df now has columns: original features + PREDICT_PROBA_0, PREDICT_PROBA_1
```

### 13.4 Sample SQL Inference

```sql
-- Batch inference using Model Registry (correct Snowflake syntax)
WITH model_version AS (
    SELECT SYSTEM$GET_MODEL_VERSION('MORTGAGE_LENDING_ML.MODELS.MORTGAGE_APPROVAL_MODEL', 'v1') AS mv
)
SELECT 
    na.LOAN_ID,
    na.LOAN_TYPE_NAME,
    na.LOAN_PURPOSE_NAME,
    na.APPLICANT_INCOME_000S,
    na.LOAN_AMOUNT_000S,
    na.COUNTY_NAME,
    MORTGAGE_LENDING_ML.MODELS.MORTGAGE_APPROVAL_MODEL!PREDICT(
        na.LOAN_TYPE_NAME,
        na.LOAN_PURPOSE_NAME,
        na.APPLICANT_INCOME_000S,
        na.LOAN_AMOUNT_000S,
        na.COUNTY_NAME
    ) AS PREDICTION
FROM NEW_APPLICATIONS na;
```

### 13.5 Data Distribution Summary

**Loan Types**:
| Type | Count | Percentage |
|------|-------|------------|
| Conventional | 282,362 | 76.5% |
| FHA-insured | 69,866 | 18.9% |
| VA-guaranteed | 13,590 | 3.7% |
| FSA/RHS-guaranteed | 3,427 | 0.9% |

**Loan Purposes**:
| Purpose | Count | Percentage |
|---------|-------|------------|
| Home purchase | 192,590 | 52.2% |
| Refinancing | 135,113 | 36.6% |
| Home improvement | 41,542 | 11.2% |

**Top 10 Counties by Volume**:
| County | Applications |
|--------|--------------|
| Suffolk County | 37,630 |
| Nassau County | 31,697 |
| Queens County | 30,746 |
| Kings County | 26,962 |
| Erie County | 22,488 |
| Monroe County | 21,106 |
| New York County | 20,166 |
| Westchester County | 19,846 |
| Onondaga County | 12,795 |
| Richmond County | 9,943 |

---

## Document Approval

| Role | Name | Signature | Date |
|------|------|-----------|------|
| Product Owner | | | |
| ML Engineering Lead | | | |
| Data Engineering Lead | | | |
| Business Stakeholder | | | |

---

*End of Document*
