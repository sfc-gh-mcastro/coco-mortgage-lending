-- ============================================================================
-- Mortgage Lending Prediction ML - Phase 4: Observability Infrastructure
-- ============================================================================
-- This script creates all Snowflake objects required for ML Observability
-- including MODEL MONITOR, baseline tables, views, and alerts
-- Database: COCO_MORTGAGE_LENDING_ML
-- ============================================================================

USE DATABASE COCO_MORTGAGE_LENDING_ML;
USE WAREHOUSE COCO_ML_WH_S;

-- ============================================================================
-- 1. CREATE MONITORING SCHEMA (Optional - can use PREDICTIONS schema)
-- ============================================================================

-- Create dedicated monitoring schema for observability objects
CREATE SCHEMA IF NOT EXISTS MONITORING
    COMMENT = 'ML Observability - model monitors, drift detection, alerts';

-- ============================================================================
-- 2. CREATE MONITORING SOURCE VIEW
-- ============================================================================
-- MODEL MONITOR requires a source table/view with:
-- - Features (for drift detection)
-- - Predictions (for performance metrics)
-- - Actuals (optional, for accuracy metrics)
-- - Timestamp column (TIMESTAMP_NTZ)
-- - ID column

USE SCHEMA PREDICTIONS;

-- Create view joining predictions with input features
-- This view serves as the SOURCE for MODEL MONITOR
CREATE OR REPLACE VIEW PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING AS
SELECT
    -- ID columns
    p.PREDICTION_ID,
    p.LOAN_ID,
    
    -- Timestamp (must be TIMESTAMP_NTZ for MODEL MONITOR)
    p.PREDICTION_TS::TIMESTAMP_NTZ AS PREDICTION_TS,
    
    -- Input Features (for drift detection)
    r.LOAN_TYPE_NAME,
    r.LOAN_PURPOSE_NAME,
    r.APPLICANT_INCOME_000S,
    r.LOAN_AMOUNT_000S,
    r.COUNTY_NAME,
    
    -- Derived features
    COALESCE(r.LOAN_AMOUNT_000S / NULLIF(r.APPLICANT_INCOME_000S, 0), 0) AS LOAN_TO_INCOME_RATIO,
    IFF(r.APPLICANT_INCOME_000S IS NOT NULL AND r.APPLICANT_INCOME_000S > 0, 1, 0) AS INCOME_AVAILABLE_FLAG,
    
    -- Prediction outputs (must be NUMBER for MODEL MONITOR)
    CASE WHEN p.PREDICTED_CLASS = 'Approve' THEN 1 ELSE 0 END AS PREDICTED_CLASS_NUM,
    p.APPROVAL_PROBABILITY,
    p.DENIAL_PROBABILITY,
    
    -- Model metadata
    p.MODEL_NAME,
    p.MODEL_VERSION,
    
    -- Actual outcome (if available - join with ground truth table if exists)
    -- For now, using the original MORTGAGERESPONSE as ground truth
    r.MORTGAGERESPONSE::NUMBER AS ACTUAL_CLASS_NUM
    
FROM PREDICTIONS.MORTGAGE_PREDICTIONS p
LEFT JOIN RAW.MORTGAGE_APPLICATIONS_RAW r
    ON p.LOAN_ID = r.LOAN_ID;

COMMENT ON VIEW PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING IS 
    'Monitoring view joining predictions with input features for MODEL MONITOR';

-- ============================================================================
-- 3. CREATE BASELINE TABLE
-- ============================================================================
-- Baseline represents the training data distribution
-- Used by MODEL MONITOR for drift detection

CREATE OR REPLACE TABLE PREDICTIONS.MONITORING_BASELINE AS
SELECT
    -- ID columns (must match source view schema)
    ROW_NUMBER() OVER (ORDER BY LOAN_ID) AS PREDICTION_ID,
    LOAN_ID,
    
    -- Timestamp (convert to TIMESTAMP_NTZ)
    TS::TIMESTAMP_NTZ AS PREDICTION_TS,
    
    -- Features (same structure as monitoring view)
    LOAN_TYPE_NAME,
    LOAN_PURPOSE_NAME,
    APPLICANT_INCOME_000S,
    LOAN_AMOUNT_000S,
    COUNTY_NAME,
    
    -- Derived features
    COALESCE(LOAN_AMOUNT_000S / NULLIF(APPLICANT_INCOME_000S, 0), 0) AS LOAN_TO_INCOME_RATIO,
    IFF(APPLICANT_INCOME_000S IS NOT NULL AND APPLICANT_INCOME_000S > 0, 1, 0) AS INCOME_AVAILABLE_FLAG,
    
    -- Simulated predictions using training data
    -- (In production, use actual baseline predictions)
    MORTGAGERESPONSE::NUMBER AS PREDICTED_CLASS_NUM,
    -- Cast to FLOAT to match source view types
    (CASE WHEN MORTGAGERESPONSE = '1' THEN 0.75 ELSE 0.25 END)::FLOAT AS APPROVAL_PROBABILITY,
    (CASE WHEN MORTGAGERESPONSE = '1' THEN 0.25 ELSE 0.75 END)::FLOAT AS DENIAL_PROBABILITY,
    
    -- Model metadata (must match source view schema)
    'MORTGAGE_LENDING_XGBOOST' AS MODEL_NAME,
    'v2' AS MODEL_VERSION,
    
    -- Actual outcomes
    MORTGAGERESPONSE::NUMBER AS ACTUAL_CLASS_NUM

FROM RAW.MORTGAGE_APPLICATIONS_RAW
WHERE TS IS NOT NULL
LIMIT 50000;  -- Sample for baseline (adjust as needed)

COMMENT ON TABLE PREDICTIONS.MONITORING_BASELINE IS 
    'Baseline data snapshot for drift detection - represents training distribution';

-- ============================================================================
-- 4. VERIFY DATA STRUCTURES
-- ============================================================================

-- Check monitoring view structure
DESCRIBE VIEW PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING;

-- Check baseline table structure
DESCRIBE TABLE PREDICTIONS.MONITORING_BASELINE;

-- Verify data exists in baseline
SELECT COUNT(*) AS BASELINE_COUNT FROM PREDICTIONS.MONITORING_BASELINE;

-- ============================================================================
-- 5. CREATE MODEL MONITOR
-- ============================================================================
-- Note: This requires the model to be registered in Model Registry
-- Model: MORTGAGE_LENDING_XGBOOST version v2

USE SCHEMA MODELS;

-- Drop existing monitor if exists (monitors cannot be altered for basic config)
DROP MODEL MONITOR IF EXISTS MORTGAGE_MODEL_MONITOR;

-- Create Model Monitor
CREATE MODEL MONITOR MORTGAGE_MODEL_MONITOR WITH
    -- Model reference
    MODEL = MORTGAGE_LENDING_XGBOOST
    VERSION = 'v2'
    FUNCTION = 'predict'
    
    -- Data sources
    SOURCE = PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    BASELINE = PREDICTIONS.MONITORING_BASELINE
    
    -- Compute resources
    WAREHOUSE = COCO_ML_WH_S
    
    -- Refresh configuration
    REFRESH_INTERVAL = '1 hour'
    AGGREGATION_WINDOW = '1 day'
    
    -- Column mappings
    TIMESTAMP_COLUMN = PREDICTION_TS
    ID_COLUMNS = ('PREDICTION_ID')
    
    -- Prediction columns (for classification)
    PREDICTION_CLASS_COLUMNS = ('PREDICTED_CLASS_NUM')
    PREDICTION_SCORE_COLUMNS = ('APPROVAL_PROBABILITY')
    
    -- Actual columns (for performance metrics)
    ACTUAL_CLASS_COLUMNS = ('ACTUAL_CLASS_NUM')
    
    -- Segment columns (for fairness monitoring)
    SEGMENT_COLUMNS = ('COUNTY_NAME', 'LOAN_TYPE_NAME');

-- Verify monitor creation
DESCRIBE MODEL MONITOR MORTGAGE_MODEL_MONITOR;

-- Show all monitors
SHOW MODEL MONITORS;

-- ============================================================================
-- 6. CREATE NOTIFICATION INTEGRATION (for email alerts)
-- ============================================================================
-- Note: Requires ACCOUNTADMIN role and email integration setup
-- Uncomment and configure as needed

-- CREATE OR REPLACE NOTIFICATION INTEGRATION ML_EMAIL_NOTIFICATION
--     TYPE = EMAIL
--     ENABLED = TRUE
--     ALLOWED_RECIPIENTS = ('ml-team@company.com');

-- ============================================================================
-- 7. CREATE ALERTS
-- ============================================================================
USE SCHEMA MONITORING;

-- -----------------------------------------------------------------------------
-- Alert: Model Performance Critical (AUC-ROC < 0.78)
-- -----------------------------------------------------------------------------
CREATE OR REPLACE ALERT ALERT_MODEL_PERFORMANCE_CRITICAL
    WAREHOUSE = COCO_ML_WH_S
    SCHEDULE = '60 MINUTES'
    COMMENT = 'Alert when model AUC-ROC drops below critical threshold (0.78)'
    IF (
        EXISTS (
            SELECT 1 
            FROM TABLE(MODEL_MONITOR_PERFORMANCE_METRIC(
                'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
                'AUC',
                'DAY',
                DATEADD('day', -7, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
                CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
            ))
            WHERE VALUE < 0.78
            AND VALUE IS NOT NULL
        )
    )
    THEN
        -- Action: Log to table (can be extended to email notification)
        INSERT INTO MONITORING.ALERT_LOG (ALERT_NAME, ALERT_TIME, ALERT_MESSAGE, SEVERITY)
        VALUES (
            'ALERT_MODEL_PERFORMANCE_CRITICAL',
            CURRENT_TIMESTAMP(),
            'Model AUC-ROC has dropped below critical threshold (0.78). Immediate attention required.',
            'CRITICAL'
        );

-- -----------------------------------------------------------------------------
-- Alert: Model Performance Warning (AUC-ROC < 0.82)
-- -----------------------------------------------------------------------------
CREATE OR REPLACE ALERT ALERT_MODEL_PERFORMANCE_WARNING
    WAREHOUSE = COCO_ML_WH_S
    SCHEDULE = '60 MINUTES'
    COMMENT = 'Alert when model AUC-ROC drops below warning threshold (0.82)'
    IF (
        EXISTS (
            SELECT 1 
            FROM TABLE(MODEL_MONITOR_PERFORMANCE_METRIC(
                'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
                'AUC',
                'DAY',
                DATEADD('day', -7, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
                CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
            ))
            WHERE VALUE < 0.82 AND VALUE >= 0.78
            AND VALUE IS NOT NULL
        )
    )
    THEN
        INSERT INTO MONITORING.ALERT_LOG (ALERT_NAME, ALERT_TIME, ALERT_MESSAGE, SEVERITY)
        VALUES (
            'ALERT_MODEL_PERFORMANCE_WARNING',
            CURRENT_TIMESTAMP(),
            'Model AUC-ROC has dropped below warning threshold (0.82). Monitor closely.',
            'WARNING'
        );

-- -----------------------------------------------------------------------------
-- Alert: Data Drift Detected (PSI > 0.2)
-- -----------------------------------------------------------------------------
CREATE OR REPLACE ALERT ALERT_DATA_DRIFT_DETECTED
    WAREHOUSE = COCO_ML_WH_S
    SCHEDULE = '60 MINUTES'
    COMMENT = 'Alert when PSI drift exceeds threshold (0.2) on any monitored feature'
    IF (
        EXISTS (
            SELECT 1 
            FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
                'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
                'PSI',
                'LOAN_AMOUNT_000S',
                'DAY',
                DATEADD('day', -7, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
                CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
            ))
            WHERE VALUE > 0.2
            AND VALUE IS NOT NULL
        )
    )
    THEN
        INSERT INTO MONITORING.ALERT_LOG (ALERT_NAME, ALERT_TIME, ALERT_MESSAGE, SEVERITY)
        VALUES (
            'ALERT_DATA_DRIFT_DETECTED',
            CURRENT_TIMESTAMP(),
            'Data drift detected: PSI > 0.2 on LOAN_AMOUNT_000S. Review feature distributions.',
            'WARNING'
        );

-- -----------------------------------------------------------------------------
-- Alert: Prediction Volume Anomaly
-- -----------------------------------------------------------------------------
CREATE OR REPLACE ALERT ALERT_PREDICTION_VOLUME_ANOMALY
    WAREHOUSE = COCO_ML_WH_S
    SCHEDULE = '60 MINUTES'
    COMMENT = 'Alert when prediction volume deviates significantly from baseline'
    IF (
        EXISTS (
            SELECT 1
            FROM (
                SELECT 
                    COUNT(*) AS recent_count,
                    (SELECT COUNT(*) / 7 FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING 
                     WHERE PREDICTION_TS >= DATEADD('day', -14, CURRENT_TIMESTAMP())
                       AND PREDICTION_TS < DATEADD('day', -7, CURRENT_TIMESTAMP())) AS baseline_daily_avg
                FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
                WHERE PREDICTION_TS >= DATEADD('day', -1, CURRENT_TIMESTAMP())
            )
            WHERE recent_count > baseline_daily_avg * 2  -- 100% increase
               OR recent_count < baseline_daily_avg * 0.5  -- 50% decrease
        )
    )
    THEN
        INSERT INTO MONITORING.ALERT_LOG (ALERT_NAME, ALERT_TIME, ALERT_MESSAGE, SEVERITY)
        VALUES (
            'ALERT_PREDICTION_VOLUME_ANOMALY',
            CURRENT_TIMESTAMP(),
            'Prediction volume anomaly detected. Volume differs >50% from 7-day baseline.',
            'WARNING'
        );

-- ============================================================================
-- 8. CREATE ALERT LOG TABLE
-- ============================================================================
USE SCHEMA MONITORING;

CREATE TABLE IF NOT EXISTS MONITORING.ALERT_LOG (
    ALERT_ID NUMBER AUTOINCREMENT,
    ALERT_NAME VARCHAR(100) NOT NULL,
    ALERT_TIME TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    ALERT_MESSAGE VARCHAR(1000),
    SEVERITY VARCHAR(20),  -- CRITICAL, WARNING, INFO
    ACKNOWLEDGED BOOLEAN DEFAULT FALSE,
    ACKNOWLEDGED_BY VARCHAR(100),
    ACKNOWLEDGED_AT TIMESTAMP_NTZ,
    RESOLUTION_NOTES VARCHAR(2000),
    CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
)
COMMENT = 'Log of all ML monitoring alerts';

-- ============================================================================
-- 9. ENABLE ALERTS
-- ============================================================================

-- Note: Alerts are created in suspended state by default
-- Enable alerts when ready for production

ALTER ALERT ALERT_MODEL_PERFORMANCE_CRITICAL RESUME;
ALTER ALERT ALERT_MODEL_PERFORMANCE_WARNING RESUME;
ALTER ALERT ALERT_DATA_DRIFT_DETECTED RESUME;
ALTER ALERT ALERT_PREDICTION_VOLUME_ANOMALY RESUME;

-- Show alert status
SHOW ALERTS IN SCHEMA MONITORING;

-- ============================================================================
-- 10. CREATE HELPER VIEWS FOR DASHBOARD
-- ============================================================================

-- View: Daily prediction summary
CREATE OR REPLACE VIEW MONITORING.V_DAILY_PREDICTION_SUMMARY AS
SELECT
    DATE_TRUNC('day', PREDICTION_TS) AS PREDICTION_DATE,
    COUNT(*) AS TOTAL_PREDICTIONS,
    SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) AS APPROVED_COUNT,
    SUM(CASE WHEN PREDICTED_CLASS_NUM = 0 THEN 1 ELSE 0 END) AS DENIED_COUNT,
    AVG(APPROVAL_PROBABILITY) AS AVG_APPROVAL_PROBABILITY,
    STDDEV(APPROVAL_PROBABILITY) AS STDDEV_APPROVAL_PROBABILITY,
    COUNT(DISTINCT COUNTY_NAME) AS UNIQUE_COUNTIES,
    COUNT(DISTINCT LOAN_TYPE_NAME) AS UNIQUE_LOAN_TYPES
FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
GROUP BY DATE_TRUNC('day', PREDICTION_TS)
ORDER BY PREDICTION_DATE DESC;

-- View: County-level fairness metrics
CREATE OR REPLACE VIEW MONITORING.V_COUNTY_FAIRNESS_METRICS AS
SELECT
    COUNTY_NAME,
    COUNT(*) AS TOTAL_APPLICATIONS,
    SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) AS APPROVED_COUNT,
    SUM(CASE WHEN PREDICTED_CLASS_NUM = 0 THEN 1 ELSE 0 END) AS DENIED_COUNT,
    ROUND(SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS APPROVAL_RATE_PCT,
    AVG(APPROVAL_PROBABILITY) AS AVG_APPROVAL_PROBABILITY,
    AVG(LOAN_AMOUNT_000S) AS AVG_LOAN_AMOUNT,
    AVG(APPLICANT_INCOME_000S) AS AVG_INCOME
FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
GROUP BY COUNTY_NAME
ORDER BY TOTAL_APPLICATIONS DESC;

-- View: Recent alerts
CREATE OR REPLACE VIEW MONITORING.V_RECENT_ALERTS AS
SELECT
    ALERT_ID,
    ALERT_NAME,
    ALERT_TIME,
    ALERT_MESSAGE,
    SEVERITY,
    ACKNOWLEDGED,
    DATEDIFF('hour', ALERT_TIME, CURRENT_TIMESTAMP()) AS HOURS_AGO
FROM MONITORING.ALERT_LOG
WHERE ALERT_TIME >= DATEADD('day', -7, CURRENT_TIMESTAMP())
ORDER BY ALERT_TIME DESC;

-- ============================================================================
-- 11. GRANT PERMISSIONS
-- ============================================================================

-- Get current role for grants
SET CURRENT_USER_ROLE = (SELECT CURRENT_ROLE());

-- Grant permissions on monitoring schema
GRANT USAGE ON SCHEMA MONITORING TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL TABLES IN SCHEMA MONITORING TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL VIEWS IN SCHEMA MONITORING TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE TABLES IN SCHEMA MONITORING TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE VIEWS IN SCHEMA MONITORING TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- ============================================================================
-- 12. VERIFICATION QUERIES
-- ============================================================================

-- Verify monitoring view
SELECT * FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING LIMIT 5;

-- Verify baseline table
SELECT * FROM PREDICTIONS.MONITORING_BASELINE LIMIT 5;

-- Verify model monitor
DESCRIBE MODEL MONITOR COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR;

-- Verify alerts
SHOW ALERTS IN SCHEMA MONITORING;

-- Check alert log
SELECT * FROM MONITORING.ALERT_LOG ORDER BY ALERT_TIME DESC LIMIT 10;

-- ============================================================================
-- Setup Complete!
-- 
-- Next Steps:
-- 1. Run notebook 04_observability_setup.ipynb to test monitoring
-- 2. Deploy Streamlit dashboard (app/monitoring_dashboard.py)
-- 3. Configure email notifications (optional)
-- 4. Review runbooks in docs/runbooks/
-- ============================================================================
