-- ============================================================================
-- Mortgage Lending ML - Observability Operational Queries
-- ============================================================================
-- Quick-reference SQL queries for day-to-day monitoring operations.
-- Run these against: COCO_MORTGAGE_LENDING_ML.OBSERVABILITY
-- ============================================================================

USE DATABASE COCO_MORTGAGE_LENDING_ML;
USE SCHEMA OBSERVABILITY;
USE WAREHOUSE COCO_ML_WH_S;

-- ============================================================================
-- 1. HEALTH CHECK - Run this first to get overall status
-- ============================================================================

-- Latest model performance
SELECT * FROM V_LATEST_PERFORMANCE;

-- Any unresolved alerts?
SELECT * FROM V_UNRESOLVED_ALERTS;

-- Any features drifting?
SELECT * FROM V_ACTIVE_DRIFT WHERE IS_DRIFTED = TRUE;

-- ============================================================================
-- 2. PERFORMANCE TREND - Track metrics over time
-- ============================================================================

-- Performance over last 30 days
SELECT
    MODEL_NAME,
    MODEL_VERSION,
    EVALUATION_TS,
    AUC_ROC,
    ACCURACY,
    PRECISION_DENY,
    RECALL_DENY,
    AUC_ROC_ROLLING_5
FROM V_PERFORMANCE_TREND
WHERE EVALUATION_TS >= DATEADD('day', -30, CURRENT_TIMESTAMP())
ORDER BY EVALUATION_TS DESC;

-- ============================================================================
-- 3. DRIFT ANALYSIS - Investigate data distribution changes
-- ============================================================================

-- Latest drift scores per feature
SELECT
    FEATURE_NAME,
    DRIFT_METHOD,
    DRIFT_SCORE,
    DRIFT_THRESHOLD,
    IS_DRIFTED,
    DETECTION_TS,
    CASE
        WHEN DRIFT_METHOD = 'PSI' AND DRIFT_SCORE < 0.1 THEN 'NO_CHANGE'
        WHEN DRIFT_METHOD = 'PSI' AND DRIFT_SCORE < 0.2 THEN 'MODERATE'
        WHEN DRIFT_METHOD = 'PSI' AND DRIFT_SCORE >= 0.2 THEN 'SIGNIFICANT'
        WHEN DRIFT_METHOD = 'CHI_SQUARED' AND P_VALUE >= 0.05 THEN 'NO_CHANGE'
        ELSE 'SIGNIFICANT'
    END AS DRIFT_SEVERITY
FROM V_ACTIVE_DRIFT
ORDER BY IS_DRIFTED DESC, DRIFT_SCORE DESC;

-- Drift history for a specific feature
SELECT *
FROM DATA_DRIFT_METRICS
WHERE FEATURE_NAME = 'LOAN_AMOUNT_000S'  -- Change as needed
ORDER BY DETECTION_TS DESC
LIMIT 20;

-- ============================================================================
-- 4. PREDICTION VOLUME - Monitor for anomalies
-- ============================================================================

SELECT * FROM V_PREDICTION_VOLUME LIMIT 30;

-- County-level approval rates (fairness monitoring)
SELECT
    COUNTY_NAME,
    COUNT(*) AS PREDICTION_COUNT,
    AVG(CASE WHEN PREDICTED_CLASS = 1 THEN 1.0 ELSE 0.0 END) AS APPROVAL_RATE,
    AVG(CONFIDENCE) AS AVG_CONFIDENCE
FROM PREDICTION_LOG
WHERE PREDICTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
  AND COUNTY_NAME IS NOT NULL
GROUP BY COUNTY_NAME
HAVING COUNT(*) >= 10
ORDER BY APPROVAL_RATE ASC;

-- ============================================================================
-- 5. ALERT MANAGEMENT
-- ============================================================================

-- View all alerts (last 30 days)
SELECT *
FROM ALERT_HISTORY
WHERE ALERT_TS >= DATEADD('day', -30, CURRENT_TIMESTAMP())
ORDER BY ALERT_TS DESC;

-- Resolve an alert (replace with actual ALERT_ID)
-- CALL RESOLVE_ALERT(1, 'Investigated - no action needed, metrics recovered after data refresh');

-- ============================================================================
-- 6. RETRAINING MANAGEMENT
-- ============================================================================

-- Check if retraining is needed
CALL CHECK_RETRAINING_TRIGGERS('MORTGAGE_LENDING_XGBOOST');

-- Retraining history
SELECT * FROM V_RETRAINING_STATUS;

-- ============================================================================
-- 7. TASK MANAGEMENT
-- ============================================================================

-- View task status
SHOW TASKS IN SCHEMA OBSERVABILITY;

-- Resume all monitoring tasks (run once for production)
-- ALTER TASK TASK_DAILY_VOLUME_CHECK RESUME;
-- ALTER TASK TASK_WEEKLY_RETRAIN_CHECK RESUME;
-- ALTER TASK TASK_DAILY_FAIRNESS_CHECK RESUME;

-- Suspend all monitoring tasks (for maintenance)
-- ALTER TASK TASK_DAILY_VOLUME_CHECK SUSPEND;
-- ALTER TASK TASK_WEEKLY_RETRAIN_CHECK SUSPEND;
-- ALTER TASK TASK_DAILY_FAIRNESS_CHECK SUSPEND;

-- View task history
SELECT *
FROM TABLE(INFORMATION_SCHEMA.TASK_HISTORY(
    SCHEDULED_TIME_RANGE_START => DATEADD('day', -7, CURRENT_TIMESTAMP()),
    RESULT_LIMIT => 50
))
WHERE DATABASE_NAME = 'COCO_MORTGAGE_LENDING_ML'
  AND SCHEMA_NAME = 'OBSERVABILITY'
ORDER BY SCHEDULED_TIME DESC;
