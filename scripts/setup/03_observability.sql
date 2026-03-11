-- ============================================================================
-- Mortgage Lending Prediction ML - Phase 4: Observability Infrastructure
-- ============================================================================
-- This script creates Snowflake objects for model monitoring, drift detection,
-- and alerting as defined in the PRD (FR-21 through FR-24).
-- ============================================================================

USE DATABASE COCO_MORTGAGE_LENDING_ML;
USE SCHEMA PREDICTIONS;
USE WAREHOUSE COCO_ML_WH_S;

-- ============================================================================
-- 1. CREATE OBSERVABILITY SCHEMA
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS OBSERVABILITY
    COMMENT = 'ML Observability - performance monitoring, drift detection, and alerting';

USE SCHEMA OBSERVABILITY;

-- ============================================================================
-- 2. MODEL PERFORMANCE METRICS TABLE (FR-21)
-- ============================================================================
-- Stores periodic model evaluation results for trend tracking.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.MODEL_PERFORMANCE_METRICS (
    METRIC_ID NUMBER(38,0) AUTOINCREMENT,
    EVALUATION_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    MODEL_NAME VARCHAR(100) NOT NULL,
    MODEL_VERSION VARCHAR(50) NOT NULL,
    -- Core classification metrics
    ACCURACY FLOAT,
    AUC_ROC FLOAT,
    PRECISION_APPROVE FLOAT,
    RECALL_APPROVE FLOAT,
    F1_APPROVE FLOAT,
    PRECISION_DENY FLOAT,
    RECALL_DENY FLOAT,
    F1_DENY FLOAT,
    -- Volume metrics
    TOTAL_PREDICTIONS NUMBER(38,0),
    APPROVED_COUNT NUMBER(38,0),
    DENIED_COUNT NUMBER(38,0),
    -- Threshold info
    DECISION_THRESHOLD FLOAT DEFAULT 0.5,
    -- Evaluation dataset info
    EVALUATION_DATASET VARCHAR(200),
    EVALUATION_WINDOW_START TIMESTAMP_NTZ,
    EVALUATION_WINDOW_END TIMESTAMP_NTZ,
    -- Metadata
    CREATED_BY VARCHAR(100) DEFAULT CURRENT_USER(),
    NOTES VARCHAR(1000)
)
COMMENT = 'Historical model performance metrics for monitoring trends (FR-21)';

-- ============================================================================
-- 3. DATA DRIFT METRICS TABLE (FR-22)
-- ============================================================================
-- Stores drift detection results for each monitored feature.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.DATA_DRIFT_METRICS (
    DRIFT_ID NUMBER(38,0) AUTOINCREMENT,
    DETECTION_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    MODEL_NAME VARCHAR(100) NOT NULL,
    MODEL_VERSION VARCHAR(50) NOT NULL,
    FEATURE_NAME VARCHAR(200) NOT NULL,
    -- Drift detection results
    DRIFT_METHOD VARCHAR(50) NOT NULL,  -- 'PSI', 'KS_TEST', 'CHI_SQUARED'
    DRIFT_SCORE FLOAT NOT NULL,
    DRIFT_THRESHOLD FLOAT NOT NULL,
    P_VALUE FLOAT,
    IS_DRIFTED BOOLEAN NOT NULL,
    -- Distribution summary
    BASELINE_MEAN FLOAT,
    BASELINE_STDDEV FLOAT,
    CURRENT_MEAN FLOAT,
    CURRENT_STDDEV FLOAT,
    BASELINE_RECORD_COUNT NUMBER(38,0),
    CURRENT_RECORD_COUNT NUMBER(38,0),
    -- Window info
    BASELINE_WINDOW_START TIMESTAMP_NTZ,
    BASELINE_WINDOW_END TIMESTAMP_NTZ,
    CURRENT_WINDOW_START TIMESTAMP_NTZ,
    CURRENT_WINDOW_END TIMESTAMP_NTZ,
    -- Metadata
    CREATED_BY VARCHAR(100) DEFAULT CURRENT_USER()
)
COMMENT = 'Data drift detection results per feature (FR-22)';

-- ============================================================================
-- 4. PREDICTION LOG TABLE (FR-24)
-- ============================================================================
-- Augments the existing PREDICTIONS.MORTGAGE_PREDICTIONS with a dedicated
-- monitoring-oriented log that includes ground truth when available.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.PREDICTION_LOG (
    LOG_ID NUMBER(38,0) AUTOINCREMENT,
    PREDICTION_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    LOAN_ID NUMBER(38,0) NOT NULL,
    MODEL_NAME VARCHAR(100) NOT NULL,
    MODEL_VERSION VARCHAR(50) NOT NULL,
    -- Prediction
    PREDICTED_CLASS NUMBER(1,0) NOT NULL,  -- 0=Deny, 1=Approve
    APPROVAL_PROBABILITY FLOAT NOT NULL,
    DENIAL_PROBABILITY FLOAT NOT NULL,
    CONFIDENCE FLOAT,  -- MAX(APPROVAL_PROBABILITY, DENIAL_PROBABILITY)
    -- Ground truth (populated later when outcome is known)
    ACTUAL_CLASS NUMBER(1,0),
    ACTUAL_UPDATED_TS TIMESTAMP_NTZ,
    -- Key input features (for drift detection without re-querying)
    LOAN_AMOUNT_000S FLOAT,
    APPLICANT_INCOME_000S FLOAT,
    LOAN_TO_INCOME_RATIO FLOAT,
    LOAN_TYPE_NAME VARCHAR(100),
    LOAN_PURPOSE_NAME VARCHAR(100),
    COUNTY_NAME VARCHAR(100),
    -- Metadata
    CREATED_BY VARCHAR(100) DEFAULT CURRENT_USER()
)
COMMENT = 'Prediction log with input features for observability (FR-24)';

-- ============================================================================
-- 5. ALERT HISTORY TABLE (FR-23)
-- ============================================================================
-- Records all triggered alerts for audit and tracking.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.ALERT_HISTORY (
    ALERT_ID NUMBER(38,0) AUTOINCREMENT,
    ALERT_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    ALERT_TYPE VARCHAR(50) NOT NULL,  -- 'PERFORMANCE_WARNING', 'PERFORMANCE_CRITICAL', 'DRIFT_WARNING', 'DRIFT_CRITICAL', 'VOLUME_ANOMALY'
    SEVERITY VARCHAR(20) NOT NULL,    -- 'WARNING', 'CRITICAL'
    MODEL_NAME VARCHAR(100) NOT NULL,
    MODEL_VERSION VARCHAR(50),
    -- Alert details
    METRIC_NAME VARCHAR(100),
    METRIC_VALUE FLOAT,
    THRESHOLD_VALUE FLOAT,
    MESSAGE VARCHAR(2000) NOT NULL,
    -- Resolution tracking
    IS_RESOLVED BOOLEAN DEFAULT FALSE,
    RESOLVED_TS TIMESTAMP_NTZ,
    RESOLVED_BY VARCHAR(100),
    RESOLUTION_NOTES VARCHAR(2000),
    -- Metadata
    CREATED_BY VARCHAR(100) DEFAULT CURRENT_USER()
)
COMMENT = 'Alert history for model degradation and drift alerts (FR-23)';

-- ============================================================================
-- 6. RETRAINING LOG TABLE (FR-24 / D4.4)
-- ============================================================================
-- Tracks retraining events and their triggers.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.RETRAINING_LOG (
    RETRAIN_ID NUMBER(38,0) AUTOINCREMENT,
    TRIGGERED_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    TRIGGER_REASON VARCHAR(100) NOT NULL,  -- 'PERFORMANCE_DEGRADATION', 'DATA_DRIFT', 'SCHEDULED', 'MANUAL'
    MODEL_NAME VARCHAR(100) NOT NULL,
    OLD_MODEL_VERSION VARCHAR(50),
    NEW_MODEL_VERSION VARCHAR(50),
    -- Trigger details
    TRIGGER_METRIC VARCHAR(100),
    TRIGGER_VALUE FLOAT,
    TRIGGER_THRESHOLD FLOAT,
    -- Retraining outcome
    STATUS VARCHAR(20) DEFAULT 'PENDING',  -- 'PENDING', 'IN_PROGRESS', 'COMPLETED', 'FAILED'
    COMPLETED_TS TIMESTAMP_NTZ,
    -- New model metrics
    NEW_AUC_ROC FLOAT,
    NEW_ACCURACY FLOAT,
    NEW_PRECISION_DENY FLOAT,
    NEW_RECALL_DENY FLOAT,
    -- Metadata
    CREATED_BY VARCHAR(100) DEFAULT CURRENT_USER(),
    NOTES VARCHAR(2000)
)
COMMENT = 'Retraining event log with trigger criteria tracking (D4.4)';

-- ============================================================================
-- 7. MONITORING CONFIGURATION TABLE
-- ============================================================================
-- Stores thresholds and configuration for monitoring jobs.

CREATE TABLE IF NOT EXISTS OBSERVABILITY.MONITORING_CONFIG (
    CONFIG_ID NUMBER(38,0) AUTOINCREMENT,
    CONFIG_KEY VARCHAR(100) NOT NULL,
    CONFIG_VALUE VARCHAR(500) NOT NULL,
    CONFIG_TYPE VARCHAR(50) NOT NULL,  -- 'PERFORMANCE_THRESHOLD', 'DRIFT_THRESHOLD', 'SCHEDULE', 'RETRAINING_TRIGGER'
    DESCRIPTION VARCHAR(500),
    IS_ACTIVE BOOLEAN DEFAULT TRUE,
    UPDATED_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    UPDATED_BY VARCHAR(100) DEFAULT CURRENT_USER()
)
COMMENT = 'Monitoring configuration and thresholds';

-- Insert default configuration from PRD Section 5.4.1
INSERT INTO OBSERVABILITY.MONITORING_CONFIG (CONFIG_KEY, CONFIG_VALUE, CONFIG_TYPE, DESCRIPTION) VALUES
    -- Performance thresholds (Warning)
    ('AUC_ROC_WARNING', '0.82', 'PERFORMANCE_THRESHOLD', 'AUC-ROC warning threshold - alert when below'),
    ('ACCURACY_WARNING', '0.82', 'PERFORMANCE_THRESHOLD', 'Accuracy warning threshold - alert when below'),
    -- Performance thresholds (Critical)
    ('AUC_ROC_CRITICAL', '0.78', 'PERFORMANCE_THRESHOLD', 'AUC-ROC critical threshold - retrain when below'),
    ('ACCURACY_CRITICAL', '0.78', 'PERFORMANCE_THRESHOLD', 'Accuracy critical threshold - retrain when below'),
    -- Drift thresholds (Numeric features - PSI)
    ('PSI_LOAN_AMOUNT_000S', '0.2', 'DRIFT_THRESHOLD', 'PSI threshold for LOAN_AMOUNT_000S'),
    ('PSI_APPLICANT_INCOME_000S', '0.2', 'DRIFT_THRESHOLD', 'PSI threshold for APPLICANT_INCOME_000S'),
    ('PSI_LOAN_TO_INCOME_RATIO', '0.2', 'DRIFT_THRESHOLD', 'PSI threshold for LOAN_TO_INCOME_RATIO'),
    -- Drift thresholds (Categorical features - Chi-squared p-value)
    ('CHI2_LOAN_TYPE', '0.05', 'DRIFT_THRESHOLD', 'Chi-squared p-value threshold for LOAN_TYPE distribution'),
    ('CHI2_COUNTY', '0.05', 'DRIFT_THRESHOLD', 'Chi-squared p-value threshold for COUNTY distribution'),
    -- Volume anomaly thresholds
    ('VOLUME_WARNING_PCT', '50', 'PERFORMANCE_THRESHOLD', 'Prediction volume anomaly warning: +/- 50% vs baseline'),
    ('VOLUME_CRITICAL_PCT', '100', 'PERFORMANCE_THRESHOLD', 'Prediction volume anomaly critical: +/- 100% vs baseline'),
    -- Retraining triggers
    ('RETRAIN_PSI_THRESHOLD', '0.25', 'RETRAINING_TRIGGER', 'PSI threshold that triggers retraining'),
    ('RETRAIN_MAX_DAYS', '90', 'RETRAINING_TRIGGER', 'Maximum days since last training before scheduled retrain'),
    -- Schedule
    ('DRIFT_CHECK_SCHEDULE', 'USING CRON 0 6 * * * America/New_York', 'SCHEDULE', 'Daily drift check at 6 AM ET'),
    ('PERFORMANCE_CHECK_SCHEDULE', 'USING CRON 0 7 * * 1 America/New_York', 'SCHEDULE', 'Weekly performance check Monday 7 AM ET');

-- ============================================================================
-- 8. VIEWS FOR MONITORING DASHBOARDS (D4.1)
-- ============================================================================

-- Latest model performance summary
CREATE OR REPLACE VIEW OBSERVABILITY.V_LATEST_PERFORMANCE AS
SELECT
    MODEL_NAME,
    MODEL_VERSION,
    EVALUATION_TS,
    AUC_ROC,
    ACCURACY,
    PRECISION_DENY,
    RECALL_DENY,
    F1_DENY,
    TOTAL_PREDICTIONS,
    DECISION_THRESHOLD,
    -- PRD threshold comparison
    CASE WHEN AUC_ROC >= 0.85 THEN 'MEETS_TARGET'
         WHEN AUC_ROC >= 0.82 THEN 'WARNING'
         WHEN AUC_ROC >= 0.78 THEN 'CRITICAL'
         ELSE 'SEVERE' END AS AUC_ROC_STATUS,
    CASE WHEN ACCURACY >= 0.85 THEN 'MEETS_TARGET'
         WHEN ACCURACY >= 0.82 THEN 'WARNING'
         WHEN ACCURACY >= 0.78 THEN 'CRITICAL'
         ELSE 'SEVERE' END AS ACCURACY_STATUS
FROM OBSERVABILITY.MODEL_PERFORMANCE_METRICS
QUALIFY ROW_NUMBER() OVER (PARTITION BY MODEL_NAME ORDER BY EVALUATION_TS DESC) = 1;

-- Performance trend over time
CREATE OR REPLACE VIEW OBSERVABILITY.V_PERFORMANCE_TREND AS
SELECT
    MODEL_NAME,
    MODEL_VERSION,
    EVALUATION_TS,
    AUC_ROC,
    ACCURACY,
    PRECISION_DENY,
    RECALL_DENY,
    TOTAL_PREDICTIONS,
    -- Rolling averages
    AVG(AUC_ROC) OVER (PARTITION BY MODEL_NAME ORDER BY EVALUATION_TS ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS AUC_ROC_ROLLING_5,
    AVG(ACCURACY) OVER (PARTITION BY MODEL_NAME ORDER BY EVALUATION_TS ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS ACCURACY_ROLLING_5
FROM OBSERVABILITY.MODEL_PERFORMANCE_METRICS
ORDER BY MODEL_NAME, EVALUATION_TS;

-- Active drift alerts
CREATE OR REPLACE VIEW OBSERVABILITY.V_ACTIVE_DRIFT AS
SELECT
    FEATURE_NAME,
    DRIFT_METHOD,
    DRIFT_SCORE,
    DRIFT_THRESHOLD,
    P_VALUE,
    IS_DRIFTED,
    DETECTION_TS,
    MODEL_NAME,
    MODEL_VERSION,
    BASELINE_MEAN,
    CURRENT_MEAN,
    BASELINE_STDDEV,
    CURRENT_STDDEV
FROM OBSERVABILITY.DATA_DRIFT_METRICS
QUALIFY ROW_NUMBER() OVER (PARTITION BY MODEL_NAME, FEATURE_NAME ORDER BY DETECTION_TS DESC) = 1;

-- Unresolved alerts
CREATE OR REPLACE VIEW OBSERVABILITY.V_UNRESOLVED_ALERTS AS
SELECT
    ALERT_ID,
    ALERT_TS,
    ALERT_TYPE,
    SEVERITY,
    MODEL_NAME,
    METRIC_NAME,
    METRIC_VALUE,
    THRESHOLD_VALUE,
    MESSAGE,
    DATEDIFF('hour', ALERT_TS, CURRENT_TIMESTAMP()) AS HOURS_UNRESOLVED
FROM OBSERVABILITY.ALERT_HISTORY
WHERE IS_RESOLVED = FALSE
ORDER BY
    CASE SEVERITY WHEN 'CRITICAL' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END,
    ALERT_TS DESC;

-- Prediction volume monitoring
CREATE OR REPLACE VIEW OBSERVABILITY.V_PREDICTION_VOLUME AS
SELECT
    DATE_TRUNC('day', PREDICTION_TS) AS PREDICTION_DATE,
    MODEL_NAME,
    MODEL_VERSION,
    COUNT(*) AS DAILY_PREDICTIONS,
    SUM(CASE WHEN PREDICTED_CLASS = 1 THEN 1 ELSE 0 END) AS DAILY_APPROVALS,
    SUM(CASE WHEN PREDICTED_CLASS = 0 THEN 1 ELSE 0 END) AS DAILY_DENIALS,
    AVG(APPROVAL_PROBABILITY) AS AVG_APPROVAL_PROB,
    AVG(CONFIDENCE) AS AVG_CONFIDENCE,
    -- Approval rate
    ROUND(SUM(CASE WHEN PREDICTED_CLASS = 1 THEN 1 ELSE 0 END)::FLOAT / NULLIF(COUNT(*), 0) * 100, 2) AS APPROVAL_RATE_PCT
FROM OBSERVABILITY.PREDICTION_LOG
GROUP BY 1, 2, 3
ORDER BY PREDICTION_DATE DESC;

-- Retraining status
CREATE OR REPLACE VIEW OBSERVABILITY.V_RETRAINING_STATUS AS
SELECT
    r.*,
    DATEDIFF('day', r.TRIGGERED_TS, CURRENT_TIMESTAMP()) AS DAYS_SINCE_TRIGGER,
    CASE
        WHEN r.STATUS = 'COMPLETED' AND r.NEW_AUC_ROC >= 0.85 THEN 'SUCCESS'
        WHEN r.STATUS = 'COMPLETED' AND r.NEW_AUC_ROC < 0.85 THEN 'PARTIAL_SUCCESS'
        WHEN r.STATUS = 'FAILED' THEN 'FAILED'
        WHEN r.STATUS = 'IN_PROGRESS' THEN 'IN_PROGRESS'
        ELSE 'PENDING'
    END AS RETRAIN_OUTCOME
FROM OBSERVABILITY.RETRAINING_LOG r
ORDER BY TRIGGERED_TS DESC;

-- ============================================================================
-- 9. STORED PROCEDURES FOR MONITORING
-- ============================================================================

-- Procedure: Log a performance evaluation
CREATE OR REPLACE PROCEDURE OBSERVABILITY.LOG_PERFORMANCE_METRICS(
    P_MODEL_NAME VARCHAR,
    P_MODEL_VERSION VARCHAR,
    P_ACCURACY FLOAT,
    P_AUC_ROC FLOAT,
    P_PRECISION_APPROVE FLOAT,
    P_RECALL_APPROVE FLOAT,
    P_F1_APPROVE FLOAT,
    P_PRECISION_DENY FLOAT,
    P_RECALL_DENY FLOAT,
    P_F1_DENY FLOAT,
    P_TOTAL_PREDICTIONS NUMBER,
    P_APPROVED_COUNT NUMBER,
    P_DENIED_COUNT NUMBER,
    P_EVALUATION_DATASET VARCHAR,
    P_NOTES VARCHAR
)
RETURNS VARCHAR
LANGUAGE SQL
AS
BEGIN
    INSERT INTO OBSERVABILITY.MODEL_PERFORMANCE_METRICS (
        MODEL_NAME, MODEL_VERSION, ACCURACY, AUC_ROC,
        PRECISION_APPROVE, RECALL_APPROVE, F1_APPROVE,
        PRECISION_DENY, RECALL_DENY, F1_DENY,
        TOTAL_PREDICTIONS, APPROVED_COUNT, DENIED_COUNT,
        EVALUATION_DATASET, NOTES
    ) VALUES (
        :P_MODEL_NAME, :P_MODEL_VERSION, :P_ACCURACY, :P_AUC_ROC,
        :P_PRECISION_APPROVE, :P_RECALL_APPROVE, :P_F1_APPROVE,
        :P_PRECISION_DENY, :P_RECALL_DENY, :P_F1_DENY,
        :P_TOTAL_PREDICTIONS, :P_APPROVED_COUNT, :P_DENIED_COUNT,
        :P_EVALUATION_DATASET, :P_NOTES
    );

    -- Check for performance degradation and create alerts
    LET v_auc_warning FLOAT := 0.82;
    LET v_auc_critical FLOAT := 0.78;
    LET v_acc_warning FLOAT := 0.82;
    LET v_acc_critical FLOAT := 0.78;

    -- AUC-ROC alerts
    IF (:P_AUC_ROC < v_auc_critical) THEN
        INSERT INTO OBSERVABILITY.ALERT_HISTORY (ALERT_TYPE, SEVERITY, MODEL_NAME, MODEL_VERSION, METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE, MESSAGE)
        VALUES ('PERFORMANCE_CRITICAL', 'CRITICAL', :P_MODEL_NAME, :P_MODEL_VERSION, 'AUC_ROC', :P_AUC_ROC, v_auc_critical,
                'CRITICAL: AUC-ROC (' || :P_AUC_ROC::VARCHAR || ') is below critical threshold (' || v_auc_critical::VARCHAR || '). Retraining recommended.');
    ELSEIF (:P_AUC_ROC < v_auc_warning) THEN
        INSERT INTO OBSERVABILITY.ALERT_HISTORY (ALERT_TYPE, SEVERITY, MODEL_NAME, MODEL_VERSION, METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE, MESSAGE)
        VALUES ('PERFORMANCE_WARNING', 'WARNING', :P_MODEL_NAME, :P_MODEL_VERSION, 'AUC_ROC', :P_AUC_ROC, v_auc_warning,
                'WARNING: AUC-ROC (' || :P_AUC_ROC::VARCHAR || ') is below warning threshold (' || v_auc_warning::VARCHAR || '). Monitor closely.');
    END IF;

    -- Accuracy alerts
    IF (:P_ACCURACY < v_acc_critical) THEN
        INSERT INTO OBSERVABILITY.ALERT_HISTORY (ALERT_TYPE, SEVERITY, MODEL_NAME, MODEL_VERSION, METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE, MESSAGE)
        VALUES ('PERFORMANCE_CRITICAL', 'CRITICAL', :P_MODEL_NAME, :P_MODEL_VERSION, 'ACCURACY', :P_ACCURACY, v_acc_critical,
                'CRITICAL: Accuracy (' || :P_ACCURACY::VARCHAR || ') is below critical threshold (' || v_acc_critical::VARCHAR || '). Retraining recommended.');
    ELSEIF (:P_ACCURACY < v_acc_warning) THEN
        INSERT INTO OBSERVABILITY.ALERT_HISTORY (ALERT_TYPE, SEVERITY, MODEL_NAME, MODEL_VERSION, METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE, MESSAGE)
        VALUES ('PERFORMANCE_WARNING', 'WARNING', :P_MODEL_NAME, :P_MODEL_VERSION, 'ACCURACY', :P_ACCURACY, v_acc_warning,
                'WARNING: Accuracy (' || :P_ACCURACY::VARCHAR || ') is below warning threshold (' || v_acc_warning::VARCHAR || '). Monitor closely.');
    END IF;

    RETURN 'Performance metrics logged successfully. Model: ' || :P_MODEL_NAME || ' Version: ' || :P_MODEL_VERSION;
END;

-- Procedure: Log a drift detection result
CREATE OR REPLACE PROCEDURE OBSERVABILITY.LOG_DRIFT_METRIC(
    P_MODEL_NAME VARCHAR,
    P_MODEL_VERSION VARCHAR,
    P_FEATURE_NAME VARCHAR,
    P_DRIFT_METHOD VARCHAR,
    P_DRIFT_SCORE FLOAT,
    P_DRIFT_THRESHOLD FLOAT,
    P_P_VALUE FLOAT,
    P_BASELINE_MEAN FLOAT,
    P_BASELINE_STDDEV FLOAT,
    P_CURRENT_MEAN FLOAT,
    P_CURRENT_STDDEV FLOAT,
    P_BASELINE_COUNT NUMBER,
    P_CURRENT_COUNT NUMBER
)
RETURNS VARCHAR
LANGUAGE SQL
AS
BEGIN
    LET v_is_drifted BOOLEAN := (:P_DRIFT_SCORE > :P_DRIFT_THRESHOLD);

    INSERT INTO OBSERVABILITY.DATA_DRIFT_METRICS (
        MODEL_NAME, MODEL_VERSION, FEATURE_NAME,
        DRIFT_METHOD, DRIFT_SCORE, DRIFT_THRESHOLD, P_VALUE, IS_DRIFTED,
        BASELINE_MEAN, BASELINE_STDDEV, CURRENT_MEAN, CURRENT_STDDEV,
        BASELINE_RECORD_COUNT, CURRENT_RECORD_COUNT
    ) VALUES (
        :P_MODEL_NAME, :P_MODEL_VERSION, :P_FEATURE_NAME,
        :P_DRIFT_METHOD, :P_DRIFT_SCORE, :P_DRIFT_THRESHOLD, :P_P_VALUE, v_is_drifted,
        :P_BASELINE_MEAN, :P_BASELINE_STDDEV, :P_CURRENT_MEAN, :P_CURRENT_STDDEV,
        :P_BASELINE_COUNT, :P_CURRENT_COUNT
    );

    -- Create alert if drift detected
    IF (v_is_drifted) THEN
        LET v_severity VARCHAR := 'WARNING';
        LET v_alert_type VARCHAR := 'DRIFT_WARNING';

        IF (:P_DRIFT_SCORE > 0.25) THEN
            v_severity := 'CRITICAL';
            v_alert_type := 'DRIFT_CRITICAL';
        END IF;

        INSERT INTO OBSERVABILITY.ALERT_HISTORY (ALERT_TYPE, SEVERITY, MODEL_NAME, MODEL_VERSION, METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE, MESSAGE)
        VALUES (v_alert_type, v_severity, :P_MODEL_NAME, :P_MODEL_VERSION,
                :P_FEATURE_NAME || '_' || :P_DRIFT_METHOD, :P_DRIFT_SCORE, :P_DRIFT_THRESHOLD,
                v_severity || ': Data drift detected for feature ' || :P_FEATURE_NAME ||
                ' (' || :P_DRIFT_METHOD || ' = ' || :P_DRIFT_SCORE::VARCHAR || ', threshold = ' || :P_DRIFT_THRESHOLD::VARCHAR || ').');
    END IF;

    RETURN 'Drift metric logged. Feature: ' || :P_FEATURE_NAME || ' Drifted: ' || v_is_drifted::VARCHAR;
END;

-- Procedure: Check retraining triggers
CREATE OR REPLACE PROCEDURE OBSERVABILITY.CHECK_RETRAINING_TRIGGERS(
    P_MODEL_NAME VARCHAR
)
RETURNS VARCHAR
LANGUAGE SQL
AS
BEGIN
    LET v_trigger_reason VARCHAR := NULL;
    LET v_trigger_metric VARCHAR := NULL;
    LET v_trigger_value FLOAT := NULL;
    LET v_trigger_threshold FLOAT := NULL;

    -- Check 1: Critical performance breach
    SELECT METRIC_NAME, METRIC_VALUE, THRESHOLD_VALUE
    INTO :v_trigger_metric, :v_trigger_value, :v_trigger_threshold
    FROM OBSERVABILITY.ALERT_HISTORY
    WHERE MODEL_NAME = :P_MODEL_NAME
      AND SEVERITY = 'CRITICAL'
      AND ALERT_TYPE LIKE 'PERFORMANCE%'
      AND IS_RESOLVED = FALSE
    ORDER BY ALERT_TS DESC
    LIMIT 1;

    IF (v_trigger_metric IS NOT NULL) THEN
        v_trigger_reason := 'PERFORMANCE_DEGRADATION';
    END IF;

    -- Check 2: Critical drift (PSI > 0.25)
    IF (v_trigger_reason IS NULL) THEN
        SELECT FEATURE_NAME || '_' || DRIFT_METHOD, DRIFT_SCORE, 0.25
        INTO :v_trigger_metric, :v_trigger_value, :v_trigger_threshold
        FROM OBSERVABILITY.DATA_DRIFT_METRICS
        WHERE MODEL_NAME = :P_MODEL_NAME
          AND DRIFT_SCORE > 0.25
          AND DETECTION_TS >= DATEADD('day', -7, CURRENT_TIMESTAMP())
        ORDER BY DETECTION_TS DESC
        LIMIT 1;

        IF (v_trigger_metric IS NOT NULL) THEN
            v_trigger_reason := 'DATA_DRIFT';
        END IF;
    END IF;

    -- Check 3: Scheduled retraining (90 days since last training)
    IF (v_trigger_reason IS NULL) THEN
        LET v_last_retrain TIMESTAMP_NTZ;
        SELECT MAX(COMPLETED_TS)
        INTO :v_last_retrain
        FROM OBSERVABILITY.RETRAINING_LOG
        WHERE MODEL_NAME = :P_MODEL_NAME AND STATUS = 'COMPLETED';

        IF (v_last_retrain IS NULL OR DATEDIFF('day', v_last_retrain, CURRENT_TIMESTAMP()) > 90) THEN
            v_trigger_reason := 'SCHEDULED';
            v_trigger_metric := 'DAYS_SINCE_LAST_RETRAIN';
            v_trigger_value := COALESCE(DATEDIFF('day', v_last_retrain, CURRENT_TIMESTAMP()), 999);
            v_trigger_threshold := 90;
        END IF;
    END IF;

    -- Log retraining event if triggered
    IF (v_trigger_reason IS NOT NULL) THEN
        INSERT INTO OBSERVABILITY.RETRAINING_LOG (
            TRIGGER_REASON, MODEL_NAME, TRIGGER_METRIC, TRIGGER_VALUE, TRIGGER_THRESHOLD, STATUS
        ) VALUES (
            v_trigger_reason, :P_MODEL_NAME, v_trigger_metric, v_trigger_value, v_trigger_threshold, 'PENDING'
        );

        RETURN 'RETRAIN_NEEDED: ' || v_trigger_reason || ' (metric: ' || COALESCE(v_trigger_metric, 'N/A') || ' = ' || COALESCE(v_trigger_value::VARCHAR, 'N/A') || ')';
    END IF;

    RETURN 'NO_RETRAIN_NEEDED: All metrics within acceptable ranges.';
END;

-- Procedure: Resolve an alert
CREATE OR REPLACE PROCEDURE OBSERVABILITY.RESOLVE_ALERT(
    P_ALERT_ID NUMBER,
    P_RESOLUTION_NOTES VARCHAR
)
RETURNS VARCHAR
LANGUAGE SQL
AS
BEGIN
    UPDATE OBSERVABILITY.ALERT_HISTORY
    SET IS_RESOLVED = TRUE,
        RESOLVED_TS = CURRENT_TIMESTAMP(),
        RESOLVED_BY = CURRENT_USER(),
        RESOLUTION_NOTES = :P_RESOLUTION_NOTES
    WHERE ALERT_ID = :P_ALERT_ID;

    RETURN 'Alert ' || :P_ALERT_ID::VARCHAR || ' resolved.';
END;

-- ============================================================================
-- 10. GRANT PERMISSIONS
-- ============================================================================

SET CURRENT_USER_ROLE = (SELECT CURRENT_ROLE());

GRANT ALL ON SCHEMA OBSERVABILITY TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL TABLES IN SCHEMA OBSERVABILITY TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL VIEWS IN SCHEMA OBSERVABILITY TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE TABLES IN SCHEMA OBSERVABILITY TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE VIEWS IN SCHEMA OBSERVABILITY TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- ============================================================================
-- 11. VERIFICATION
-- ============================================================================

SHOW TABLES IN SCHEMA OBSERVABILITY;
SHOW VIEWS IN SCHEMA OBSERVABILITY;
SHOW PROCEDURES IN SCHEMA OBSERVABILITY;

-- ============================================================================
-- Setup Complete!
-- Next Steps:
-- 1. Run the observability notebook (05_observability.ipynb) to populate metrics
-- 2. Configure Snowflake Tasks for scheduled monitoring
-- 3. Test alerts by simulating performance degradation
-- ============================================================================
