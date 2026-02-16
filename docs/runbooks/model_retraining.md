# Model Retraining Runbook

## Overview

This runbook describes when and how to retrain the mortgage lending prediction model (`MORTGAGE_LENDING_XGBOOST`).

## Retraining Triggers

### Automatic Triggers

The following conditions should automatically trigger model retraining:

| Trigger | Threshold | Detection Method | Priority |
|---------|-----------|------------------|----------|
| Performance Critical | AUC-ROC < 0.78 | MODEL MONITOR alert | HIGH |
| Performance Warning | AUC-ROC < 0.82 (sustained 7+ days) | MODEL MONITOR | MEDIUM |
| Critical Data Drift | PSI > 0.25 on any feature | MODEL MONITOR alert | HIGH |
| Scheduled Refresh | 90 days since last training | Calendar | LOW |

### Manual Triggers

Consider retraining when:
- Significant business rule changes affect lending criteria
- New data sources become available
- Fairness concerns are identified in county-level analysis
- Regulatory requirements change
- Feature engineering improvements are identified

## Pre-Retraining Checklist

Before initiating retraining:

- [ ] Verify sufficient training data is available (minimum 50,000 records)
- [ ] Check data quality metrics (nulls, outliers, distribution)
- [ ] Review recent alert history for patterns
- [ ] Confirm warehouse resources are available (COCO_ML_WH_M)
- [ ] Notify stakeholders of planned retraining

## Retraining Procedure

### Step 1: Data Preparation

```sql
-- Verify data freshness
SELECT 
    MIN(TS) AS EARLIEST_DATE,
    MAX(TS) AS LATEST_DATE,
    COUNT(*) AS TOTAL_RECORDS,
    COUNT(DISTINCT DATE_TRUNC('month', TS)) AS MONTHS_OF_DATA
FROM COCO_MORTGAGE_LENDING_ML.RAW.MORTGAGE_APPLICATIONS_RAW;

-- Check class distribution
SELECT 
    MORTGAGERESPONSE,
    COUNT(*) AS COUNT,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS PERCENTAGE
FROM COCO_MORTGAGE_LENDING_ML.RAW.MORTGAGE_APPLICATIONS_RAW
GROUP BY MORTGAGERESPONSE;
```

### Step 2: Execute Retraining

Option A: Using Notebook

1. Open `notebooks/03_model_training.ipynb`
2. Update version name (e.g., "v3", "v4")
3. Execute all cells
4. Verify model registration in Model Registry

Option B: Using Script

```bash
# Run training script
python scripts/train_model.py --version v3 --experiment-name "retraining-$(date +%Y%m%d)"
```

### Step 3: Model Validation

Verify the new model meets target metrics:

```sql
-- Query model metrics from registry (using Python)
-- registry.get_model("MORTGAGE_LENDING_XGBOOST").version("v3").get_metrics()
```

| Metric | Target | Action if Not Met |
|--------|--------|-------------------|
| AUC-ROC | >= 0.85 | Investigate feature engineering |
| Precision (Deny) | >= 0.70 | Adjust threshold or class weights |
| Recall (Deny) | >= 0.65 | Review false negatives |

### Step 4: Shadow Testing (Recommended)

Run new model in parallel before promotion:

```sql
-- Create shadow predictions table
CREATE OR REPLACE TABLE PREDICTIONS.SHADOW_PREDICTIONS AS
SELECT 
    LOAN_ID,
    CURRENT_TIMESTAMP() AS PREDICTION_TS,
    -- Run inference with new model version
    'v3' AS MODEL_VERSION
FROM RAW.MORTGAGE_APPLICATIONS_RAW
WHERE TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
LIMIT 1000;
```

### Step 5: Model Promotion

Once validated, promote the new model version:

```python
from snowflake.ml.registry import Registry

registry = Registry(session, "COCO_MORTGAGE_LENDING_ML", "MODELS")
model = registry.get_model("MORTGAGE_LENDING_XGBOOST")

# Set new default version
model.version("v3").set_alias("DEFAULT")
```

### Step 6: Update Model Monitor

Update the MODEL MONITOR to use the new version:

```sql
-- Drop old monitor
DROP MODEL MONITOR COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR;

-- Recreate with new version
CREATE MODEL MONITOR MORTGAGE_MODEL_MONITOR WITH
    MODEL = MORTGAGE_LENDING_XGBOOST
    VERSION = 'v3'
    FUNCTION = 'predict'
    -- ... (rest of configuration)
```

### Step 7: Post-Retraining Validation

- [ ] Verify new model is serving predictions
- [ ] Check MODEL MONITOR is refreshing correctly
- [ ] Monitor performance for 24-48 hours
- [ ] Compare metrics between old and new versions
- [ ] Update baseline table if needed

## Rollback Procedure

If the new model underperforms:

```python
# Revert to previous version
model.version("v2").set_alias("DEFAULT")
```

Then update MODEL MONITOR to reference the previous version.

## Documentation

After retraining, update:

1. `docs/project_status.md` - Update model version and metrics
2. `docs/changelog.md` - Document what triggered retraining
3. MODEL MONITOR comments - Note the reason for version change

## Contacts

| Role | Contact | Responsibility |
|------|---------|----------------|
| ML Engineer | TBD | Execute retraining |
| Data Engineer | TBD | Data pipeline issues |
| Business Owner | TBD | Approve production deployment |

## Appendix: Retraining History

| Date | Version | Trigger | Outcome |
|------|---------|---------|---------|
| 2026-01-24 | v1 | Initial training | Baseline established |
| 2026-01-24 | v2 | Threshold optimization | AUC improved |
| | | | |
