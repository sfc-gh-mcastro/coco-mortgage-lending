# Drift Investigation Runbook

## Overview

This runbook provides procedures for investigating data drift detected by the MODEL MONITOR for the mortgage lending prediction model.

## Understanding Drift

### What is Data Drift?

Data drift occurs when the statistical properties of model input features change over time, potentially degrading model performance even if the model itself hasn't changed.

### Types of Drift

| Type | Description | Example |
|------|-------------|---------|
| **Covariate Drift** | Feature distributions shift | Average loan amounts increase |
| **Prior Drift** | Target distribution shifts | Approval rates change |
| **Concept Drift** | Relationship between features and target changes | Same inputs lead to different outcomes |

### Drift Metrics

| Metric | Description | Threshold |
|--------|-------------|-----------|
| **PSI** (Population Stability Index) | Measures distribution shift | > 0.2 = significant |
| **KL Divergence** | Information theoretic distance | Context dependent |
| **JS Distance** | Symmetric version of KL | 0-1 scale |
| **Wasserstein** | Earth mover's distance | Scale dependent |

## Investigation Procedure

### Step 1: Identify Affected Features

Query drift metrics for all monitored features:

```sql
-- Check PSI for numerical features
SELECT 'LOAN_AMOUNT_000S' AS FEATURE, VALUE AS PSI
FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
    'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
    'PSI', 'LOAN_AMOUNT_000S', 'DAY',
    DATEADD('day', -30, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
    CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
)) WHERE VALUE IS NOT NULL
ORDER BY TIMESTAMP_START DESC LIMIT 1

UNION ALL

SELECT 'APPLICANT_INCOME_000S', VALUE
FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
    'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
    'PSI', 'APPLICANT_INCOME_000S', 'DAY',
    DATEADD('day', -30, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
    CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
)) WHERE VALUE IS NOT NULL
ORDER BY TIMESTAMP_START DESC LIMIT 1

UNION ALL

SELECT 'LOAN_TO_INCOME_RATIO', VALUE
FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
    'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
    'PSI', 'LOAN_TO_INCOME_RATIO', 'DAY',
    DATEADD('day', -30, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
    CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
)) WHERE VALUE IS NOT NULL
ORDER BY TIMESTAMP_START DESC LIMIT 1;
```

### Step 2: Compare Distributions

#### Numerical Features

```sql
-- Compare baseline vs current for a specific feature
WITH baseline_stats AS (
    SELECT
        'BASELINE' AS PERIOD,
        COUNT(*) AS N,
        AVG(LOAN_AMOUNT_000S) AS MEAN,
        STDDEV(LOAN_AMOUNT_000S) AS STDDEV,
        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS P25,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS MEDIAN,
        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS P75,
        MIN(LOAN_AMOUNT_000S) AS MIN_VAL,
        MAX(LOAN_AMOUNT_000S) AS MAX_VAL
    FROM PREDICTIONS.MONITORING_BASELINE
),
current_stats AS (
    SELECT
        'CURRENT' AS PERIOD,
        COUNT(*) AS N,
        AVG(LOAN_AMOUNT_000S) AS MEAN,
        STDDEV(LOAN_AMOUNT_000S) AS STDDEV,
        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS P25,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS MEDIAN,
        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY LOAN_AMOUNT_000S) AS P75,
        MIN(LOAN_AMOUNT_000S) AS MIN_VAL,
        MAX(LOAN_AMOUNT_000S) AS MAX_VAL
    FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
)
SELECT * FROM baseline_stats
UNION ALL
SELECT * FROM current_stats;
```

#### Categorical Features

```sql
-- Compare loan type distribution
WITH baseline_dist AS (
    SELECT
        'BASELINE' AS PERIOD,
        LOAN_TYPE_NAME,
        COUNT(*) AS COUNT,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS PERCENTAGE
    FROM PREDICTIONS.MONITORING_BASELINE
    GROUP BY LOAN_TYPE_NAME
),
current_dist AS (
    SELECT
        'CURRENT' AS PERIOD,
        LOAN_TYPE_NAME,
        COUNT(*) AS COUNT,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS PERCENTAGE
    FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
    GROUP BY LOAN_TYPE_NAME
)
SELECT 
    COALESCE(b.LOAN_TYPE_NAME, c.LOAN_TYPE_NAME) AS LOAN_TYPE,
    b.PERCENTAGE AS BASELINE_PCT,
    c.PERCENTAGE AS CURRENT_PCT,
    c.PERCENTAGE - b.PERCENTAGE AS DIFF
FROM baseline_dist b
FULL OUTER JOIN current_dist c ON b.LOAN_TYPE_NAME = c.LOAN_TYPE_NAME
ORDER BY ABS(c.PERCENTAGE - b.PERCENTAGE) DESC;
```

### Step 3: Temporal Analysis

Identify when drift started:

```sql
-- Track PSI over time
SELECT 
    DATE_TRUNC('day', TIMESTAMP_START) AS DATE,
    VALUE AS PSI
FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
    'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
    'PSI', 'LOAN_AMOUNT_000S', 'DAY',
    DATEADD('day', -90, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
    CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
))
WHERE VALUE IS NOT NULL
ORDER BY DATE;
```

### Step 4: Segment Analysis

Check if drift is concentrated in specific segments:

```sql
-- Drift by county
SELECT
    COUNTY_NAME,
    COUNT(*) AS VOLUME,
    AVG(LOAN_AMOUNT_000S) AS AVG_LOAN_AMOUNT,
    AVG(CASE WHEN PERIOD = 'BASELINE' THEN LOAN_AMOUNT_000S END) AS BASELINE_AVG,
    AVG(CASE WHEN PERIOD = 'CURRENT' THEN LOAN_AMOUNT_000S END) AS CURRENT_AVG
FROM (
    SELECT 'BASELINE' AS PERIOD, COUNTY_NAME, LOAN_AMOUNT_000S
    FROM PREDICTIONS.MONITORING_BASELINE
    UNION ALL
    SELECT 'CURRENT' AS PERIOD, COUNTY_NAME, LOAN_AMOUNT_000S
    FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
)
GROUP BY COUNTY_NAME
HAVING COUNT(*) > 100
ORDER BY ABS(AVG(CASE WHEN PERIOD = 'CURRENT' THEN LOAN_AMOUNT_000S END) - 
             AVG(CASE WHEN PERIOD = 'BASELINE' THEN LOAN_AMOUNT_000S END)) DESC
LIMIT 10;
```

### Step 5: Root Cause Analysis

Common causes of drift:

| Cause | Symptoms | Investigation |
|-------|----------|---------------|
| **Seasonal patterns** | Drift follows calendar patterns | Check month-over-month trends |
| **Business changes** | Sudden shift after specific date | Review business announcements |
| **Data pipeline issues** | Nulls, outliers increase | Check data quality metrics |
| **External factors** | Gradual shift over months | Review market conditions |
| **Sampling changes** | Different population sampled | Compare source data characteristics |

#### Check for Data Quality Issues

```sql
-- Null rate comparison
SELECT
    'BASELINE' AS PERIOD,
    COUNT(*) AS TOTAL,
    SUM(CASE WHEN APPLICANT_INCOME_000S IS NULL THEN 1 ELSE 0 END) AS NULL_COUNT,
    ROUND(SUM(CASE WHEN APPLICANT_INCOME_000S IS NULL THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS NULL_PCT
FROM PREDICTIONS.MONITORING_BASELINE

UNION ALL

SELECT
    'CURRENT',
    COUNT(*),
    SUM(CASE WHEN APPLICANT_INCOME_000S IS NULL THEN 1 ELSE 0 END),
    ROUND(SUM(CASE WHEN APPLICANT_INCOME_000S IS NULL THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2)
FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP());
```

#### Check for Outliers

```sql
-- Outlier detection (values beyond 3 standard deviations)
WITH stats AS (
    SELECT 
        AVG(LOAN_AMOUNT_000S) AS MEAN,
        STDDEV(LOAN_AMOUNT_000S) AS STDDEV
    FROM PREDICTIONS.MONITORING_BASELINE
)
SELECT COUNT(*) AS OUTLIER_COUNT
FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING, stats
WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
  AND ABS(LOAN_AMOUNT_000S - MEAN) > 3 * STDDEV;
```

## Resolution Actions

### If Drift is Expected (Business Change)

1. Update the baseline table:
   ```sql
   -- Refresh baseline with recent data
   CREATE OR REPLACE TABLE PREDICTIONS.MONITORING_BASELINE AS
   SELECT ... FROM RAW.MORTGAGE_APPLICATIONS_RAW
   WHERE TS >= DATEADD('month', -3, CURRENT_TIMESTAMP());
   ```

2. Document the change in `docs/changelog.md`

3. Consider retraining if drift is sustained

### If Drift is Unexpected (Data Issue)

1. Investigate data pipeline
2. Check source data quality
3. Fix root cause
4. Backfill corrected data if needed

### If Drift Impacts Performance

1. Check if model performance (AUC, precision, recall) has degraded
2. If yes, initiate model retraining (see `model_retraining.md`)
3. Consider adding features that capture the new patterns

## PSI Interpretation Guide

| PSI Range | Interpretation | Action |
|-----------|---------------|--------|
| < 0.1 | No significant change | Continue monitoring |
| 0.1 - 0.2 | Minor drift | Investigate, monitor closely |
| 0.2 - 0.25 | Significant drift | Deep investigation, prepare for retraining |
| > 0.25 | Major drift | Urgent investigation, likely retrain needed |

## Documentation Template

After completing drift investigation, document findings:

```markdown
## Drift Investigation Report

**Date:** [YYYY-MM-DD]
**Investigator:** [Name]
**Affected Features:** [list]
**PSI Values:** [values]

### Summary
[Brief description of drift detected]

### Root Cause
[Identified cause or "Unknown - under investigation"]

### Impact Assessment
- Model performance impact: [None/Minor/Significant]
- Business impact: [Description]

### Actions Taken
1. [Action 1]
2. [Action 2]

### Recommendations
- [Recommendation 1]
- [Recommendation 2]

### Follow-up Items
- [ ] [Item 1]
- [ ] [Item 2]
```

## Contacts

| Role | Contact | When to Engage |
|------|---------|----------------|
| ML Engineer | TBD | All drift investigations |
| Data Engineer | TBD | Data pipeline issues |
| Business Analyst | TBD | Business context needed |
