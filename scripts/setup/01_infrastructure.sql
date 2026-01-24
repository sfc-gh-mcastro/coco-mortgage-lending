-- ============================================================================
-- Mortgage Lending Prediction ML - Infrastructure Setup
-- ============================================================================
-- This script creates all Snowflake objects required for the ML pipeline
-- Database: COCO_MORTGAGE_LENDING_ML
-- ============================================================================

-- Use ACCOUNTADMIN for initial setup
USE ROLE ACCOUNTADMIN;

-- ============================================================================
-- 1. CREATE DATABASE
-- ============================================================================
CREATE DATABASE IF NOT EXISTS COCO_MORTGAGE_LENDING_ML
    COMMENT = 'Mortgage Lending Prediction ML Project - Demo/POC';

USE DATABASE COCO_MORTGAGE_LENDING_ML;

-- ============================================================================
-- 2. CREATE SCHEMAS
-- ============================================================================

-- RAW schema: Landing zone for source data
CREATE SCHEMA IF NOT EXISTS RAW
    COMMENT = 'Raw data landing zone - source mortgage application data';

-- FEATURES schema: Feature Store entities and feature views
CREATE SCHEMA IF NOT EXISTS FEATURES
    COMMENT = 'Feature Store - entities, feature views, and feature tables';

-- MODELS schema: Model artifacts, registry, and experiment tracking
CREATE SCHEMA IF NOT EXISTS MODELS
    COMMENT = 'Model Registry - trained models, versions, and metadata';

-- PREDICTIONS schema: Inference outputs and batch predictions
CREATE SCHEMA IF NOT EXISTS PREDICTIONS
    COMMENT = 'Prediction outputs - batch inference results with explanations';

-- ============================================================================
-- 3. CREATE WAREHOUSES
-- ============================================================================

-- Small warehouse for data exploration and light processing
CREATE WAREHOUSE IF NOT EXISTS COCO_ML_WH_S
    WAREHOUSE_SIZE = 'SMALL'
    AUTO_SUSPEND = 60
    AUTO_RESUME = TRUE
    INITIALLY_SUSPENDED = TRUE
    COMMENT = 'Small warehouse for data exploration and light ML tasks';

-- Medium warehouse for model training and heavy processing
CREATE WAREHOUSE IF NOT EXISTS COCO_ML_WH_M
    WAREHOUSE_SIZE = 'MEDIUM'
    AUTO_SUSPEND = 120
    AUTO_RESUME = TRUE
    INITIALLY_SUSPENDED = TRUE
    COMMENT = 'Medium warehouse for model training and feature engineering';

-- ============================================================================
-- 4. CREATE STAGES
-- ============================================================================
USE SCHEMA RAW;

-- Internal stage for data upload
CREATE STAGE IF NOT EXISTS DATA_STAGE
    DIRECTORY = (ENABLE = TRUE)
    COMMENT = 'Internal stage for uploading mortgage lending data files';

-- ============================================================================
-- 5. CREATE FILE FORMAT
-- ============================================================================

-- CSV file format for mortgage data
CREATE FILE FORMAT IF NOT EXISTS CSV_FORMAT
    TYPE = 'CSV'
    FIELD_DELIMITER = ','
    SKIP_HEADER = 1
    FIELD_OPTIONALLY_ENCLOSED_BY = '"'
    NULL_IF = ('NULL', 'null', '')
    EMPTY_FIELD_AS_NULL = TRUE
    COMMENT = 'CSV format for mortgage lending data import';

-- ============================================================================
-- 6. CREATE RAW TABLE
-- ============================================================================

-- Raw mortgage applications table
CREATE TABLE IF NOT EXISTS RAW.MORTGAGE_APPLICATIONS_RAW (
    LOAN_ID NUMBER(38,0) NOT NULL,
    TS TIMESTAMP_NTZ NOT NULL,
    LOAN_TYPE_NAME VARCHAR(100),
    LOAN_PURPOSE_NAME VARCHAR(100),
    APPLICANT_INCOME_000S NUMBER(10,2),
    LOAN_AMOUNT_000S NUMBER(10,2),
    COUNTY_NAME VARCHAR(100),
    MORTGAGERESPONSE VARCHAR(50) NOT NULL,
    -- Metadata columns
    _LOADED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    _SOURCE_FILE VARCHAR(500)
)
COMMENT = 'Raw mortgage application data - source of truth';

-- ============================================================================
-- 7. CREATE FEATURE TABLES (placeholder for Feature Store)
-- ============================================================================
USE SCHEMA FEATURES;

-- Entity table for loan applications
CREATE TABLE IF NOT EXISTS FEATURES.LOAN_APPLICATION_ENTITY (
    LOAN_ID NUMBER(38,0) NOT NULL PRIMARY KEY,
    TS TIMESTAMP_NTZ NOT NULL,
    CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
)
COMMENT = 'Entity table for loan applications - used by Feature Store';

-- ============================================================================
-- 8. CREATE PREDICTION OUTPUT TABLE
-- ============================================================================
USE SCHEMA PREDICTIONS;

CREATE TABLE IF NOT EXISTS PREDICTIONS.MORTGAGE_PREDICTIONS (
    PREDICTION_ID NUMBER(38,0) AUTOINCREMENT,
    LOAN_ID NUMBER(38,0) NOT NULL,
    PREDICTION_TS TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    -- Prediction outputs
    PREDICTED_CLASS VARCHAR(20),
    APPROVAL_PROBABILITY FLOAT,
    DENIAL_PROBABILITY FLOAT,
    -- SHAP explanations (stored as JSON)
    SHAP_VALUES VARIANT,
    TOP_CONTRIBUTING_FEATURES VARIANT,
    -- Model metadata
    MODEL_NAME VARCHAR(100),
    MODEL_VERSION VARCHAR(50),
    -- Audit
    CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
)
COMMENT = 'Batch prediction outputs with SHAP explanations';

-- ============================================================================
-- 9. GRANT PERMISSIONS (for demo, grant to current user's role)
-- ============================================================================

-- Get current role for grants
SET CURRENT_USER_ROLE = (SELECT CURRENT_ROLE());

-- Grant usage on database
GRANT USAGE ON DATABASE COCO_MORTGAGE_LENDING_ML TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- Grant all on schemas
GRANT ALL ON SCHEMA RAW TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON SCHEMA FEATURES TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON SCHEMA MODELS TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON SCHEMA PREDICTIONS TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- Grant usage on warehouses
GRANT USAGE ON WAREHOUSE COCO_ML_WH_S TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT USAGE ON WAREHOUSE COCO_ML_WH_M TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- Grant on stages and file formats
GRANT ALL ON STAGE RAW.DATA_STAGE TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FILE FORMAT RAW.CSV_FORMAT TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- Grant on tables
GRANT ALL ON ALL TABLES IN SCHEMA RAW TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL TABLES IN SCHEMA FEATURES TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON ALL TABLES IN SCHEMA PREDICTIONS TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- Grant future privileges
GRANT ALL ON FUTURE TABLES IN SCHEMA RAW TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE TABLES IN SCHEMA FEATURES TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE TABLES IN SCHEMA MODELS TO ROLE IDENTIFIER($CURRENT_USER_ROLE);
GRANT ALL ON FUTURE TABLES IN SCHEMA PREDICTIONS TO ROLE IDENTIFIER($CURRENT_USER_ROLE);

-- ============================================================================
-- 10. VERIFICATION QUERIES
-- ============================================================================

-- Verify database and schemas
SHOW SCHEMAS IN DATABASE COCO_MORTGAGE_LENDING_ML;

-- Verify warehouses
SHOW WAREHOUSES LIKE 'COCO_ML%';

-- Verify stages
SHOW STAGES IN SCHEMA RAW;

-- Verify tables
SHOW TABLES IN SCHEMA RAW;
SHOW TABLES IN SCHEMA FEATURES;
SHOW TABLES IN SCHEMA PREDICTIONS;

-- ============================================================================
-- Setup Complete!
-- Next Steps:
-- 1. Upload data to RAW.DATA_STAGE
-- 2. Run COPY INTO to load data
-- 3. Run feature engineering notebook
-- 4. Train and register model
-- ============================================================================
