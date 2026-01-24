"""
Feature Engineering Utilities for Mortgage Lending Prediction

This module provides feature engineering functions and Feature Store utilities
for the mortgage lending prediction project using Snowflake ML.
"""

from typing import List, Dict, Optional, Union
from snowflake.snowpark import DataFrame, Session
from snowflake.snowpark import functions as F
from snowflake.snowpark.types import StructType, StructField, StringType, DoubleType, IntegerType
from snowflake.ml.feature_store import (
    FeatureStore,
    FeatureView,
    Entity,
    CreationMode
)
from snowflake.ml.modeling.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    MinMaxScaler
)
from snowflake.ml.modeling.pipeline import Pipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# FEATURE DEFINITIONS
# ============================================================================

BASE_FEATURES: List[str] = [
    "LOAN_ID",
    "TS",
    "LOAN_TYPE_NAME",
    "LOAN_PURPOSE_NAME",
    "APPLICANT_INCOME_000S",
    "LOAN_AMOUNT_000S",
    "COUNTY_NAME"
]

DERIVED_FEATURES: List[str] = [
    "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG",
    "MONTH",
    "DAY_OF_WEEK",
    "QUARTER"
]

CATEGORICAL_FEATURES: List[str] = [
    "LOAN_TYPE_NAME",
    "LOAN_PURPOSE_NAME",
    "COUNTY_NAME"
]

NUMERIC_FEATURES: List[str] = [
    "APPLICANT_INCOME_000S",
    "LOAN_AMOUNT_000S",
    "LOAN_TO_INCOME_RATIO"
]

TARGET_COLUMN: str = "MORTGAGERESPONSE"


# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def calculate_loan_to_income_ratio(df: DataFrame) -> DataFrame:
    """
    Calculate the loan-to-income ratio.
    
    Args:
        df: Snowpark DataFrame containing LOAN_AMOUNT_000S and APPLICANT_INCOME_000S
        
    Returns:
        DataFrame with added LOAN_TO_INCOME_RATIO column
    """
    logger.info("Calculating loan-to-income ratio")
    
    # Handle division by zero by replacing with null or a default value
    df = df.with_column(
        "LOAN_TO_INCOME_RATIO",
        F.when(F.col("APPLICANT_INCOME_000S") > 0,
               F.col("LOAN_AMOUNT_000S") / F.col("APPLICANT_INCOME_000S"))
        .otherwise(F.lit(None))
    )
    
    return df


def create_income_available_flag(df: DataFrame) -> DataFrame:
    """
    Create a flag indicating whether income information is available.
    
    Args:
        df: Snowpark DataFrame containing APPLICANT_INCOME_000S
        
    Returns:
        DataFrame with added INCOME_AVAILABLE_FLAG column
    """
    logger.info("Creating income available flag")
    
    df = df.with_column(
        "INCOME_AVAILABLE_FLAG",
        F.when(F.col("APPLICANT_INCOME_000S") > 0, F.lit(1))
        .otherwise(F.lit(0))
    )
    
    return df


def extract_temporal_features(df: DataFrame) -> DataFrame:
    """
    Extract temporal features from the timestamp column.
    
    Args:
        df: Snowpark DataFrame containing TS column
        
    Returns:
        DataFrame with added MONTH, DAY_OF_WEEK, and QUARTER columns
    """
    logger.info("Extracting temporal features")
    
    df = df.with_column("MONTH", F.month(F.col("TS")))
    df = df.with_column("DAY_OF_WEEK", F.dayofweek(F.col("TS")))
    df = df.with_column("QUARTER", F.quarter(F.col("TS")))
    
    return df


def encode_categorical_features(
    df: DataFrame, 
    columns: List[str]
) -> DataFrame:
    """
    One-hot encode categorical variables.
    
    Note: This function returns the DataFrame as-is. For actual one-hot encoding,
    use the OneHotEncoder from the preprocessing pipeline or Snowpark ML.
    
    Args:
        df: Snowpark DataFrame
        columns: List of categorical column names to encode
        
    Returns:
        DataFrame (encoding should be done via Pipeline)
    """
    logger.info(f"Preparing categorical features for encoding: {columns}")
    
    # Cast categorical columns to string type if needed
    for col in columns:
        if col in df.columns:
            df = df.with_column(col, F.col(col).cast(StringType()))
    
    return df


def create_all_features(df: DataFrame) -> DataFrame:
    """
    Apply all feature engineering transformations.
    
    This is a pipeline function that applies all feature engineering steps
    in sequence.
    
    Args:
        df: Snowpark DataFrame with base features
        
    Returns:
        DataFrame with all engineered features
    """
    logger.info("Creating all features")
    
    # Apply derived features
    df = calculate_loan_to_income_ratio(df)
    df = create_income_available_flag(df)
    df = extract_temporal_features(df)
    
    # Prepare categorical features
    df = encode_categorical_features(df, CATEGORICAL_FEATURES)
    
    logger.info("Feature engineering completed")
    return df


# ============================================================================
# FEATURE STORE HELPER FUNCTIONS
# ============================================================================

def create_feature_store_entity(
    session: Session,
    entity_name: str,
    join_keys: List[str],
    database: Optional[str] = None,
    schema: Optional[str] = None
) -> Entity:
    """
    Create an entity in Snowflake Feature Store.
    
    Args:
        session: Snowpark Session
        entity_name: Name of the entity
        join_keys: List of columns to use as join keys
        database: Optional database name
        schema: Optional schema name
        
    Returns:
        Entity object
    """
    logger.info(f"Creating Feature Store entity: {entity_name}")
    
    fs = FeatureStore(
        session=session,
        database=database or session.get_current_database(),
        name=schema or session.get_current_schema(),
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.CREATE_IF_NOT_EXIST
    )
    
    entity = Entity(
        name=entity_name,
        join_keys=join_keys
    )
    
    fs.register_entity(entity)
    logger.info(f"Entity {entity_name} registered successfully")
    
    return entity


def create_feature_view(
    session: Session,
    name: str,
    entities: List[Entity],
    feature_df: DataFrame,
    refresh_freq: Optional[str] = None,
    database: Optional[str] = None,
    schema: Optional[str] = None,
    desc: Optional[str] = None
) -> FeatureView:
    """
    Create a feature view in Snowflake Feature Store.
    
    Args:
        session: Snowpark Session
        name: Name of the feature view
        entities: List of Entity objects
        feature_df: DataFrame containing features
        refresh_freq: Optional refresh frequency (e.g., "1 day", "1 hour")
        database: Optional database name
        schema: Optional schema name
        desc: Optional description
        
    Returns:
        FeatureView object
    """
    logger.info(f"Creating Feature View: {name}")
    
    fs = FeatureStore(
        session=session,
        database=database or session.get_current_database(),
        name=schema or session.get_current_schema(),
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.CREATE_IF_NOT_EXIST
    )
    
    feature_view = FeatureView(
        name=name,
        entities=entities,
        feature_df=feature_df,
        refresh_freq=refresh_freq,
        desc=desc or f"Feature view for {name}"
    )
    
    fs.register_feature_view(
        feature_view=feature_view,
        version="1.0",
        overwrite=True
    )
    
    logger.info(f"Feature View {name} created successfully")
    return feature_view


def get_training_data(
    session: Session,
    entity_df: DataFrame,
    feature_views: List[str],
    database: Optional[str] = None,
    schema: Optional[str] = None
) -> DataFrame:
    """
    Generate training data by joining entity DataFrame with feature views.
    
    Args:
        session: Snowpark Session
        entity_df: DataFrame containing entity keys and labels
        feature_views: List of feature view names to join
        database: Optional database name
        schema: Optional schema name
        
    Returns:
        DataFrame with features and labels joined
    """
    logger.info("Generating training data from Feature Store")
    
    fs = FeatureStore(
        session=session,
        database=database or session.get_current_database(),
        name=schema or session.get_current_schema(),
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.FAIL_IF_NOT_EXIST
    )
    
    training_data = fs.generate_dataset(
        spine_df=entity_df,
        features=feature_views,
        spine_timestamp_col="TS",
        include_feature_view_timestamp_col=False
    )
    
    logger.info("Training data generated successfully")
    return training_data


# ============================================================================
# PREPROCESSING PIPELINE
# ============================================================================

def create_preprocessing_pipeline(
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None
) -> Pipeline:
    """
    Create a preprocessing pipeline for the mortgage lending model.
    
    The pipeline includes:
    - StandardScaler for numeric features
    - OneHotEncoder for categorical features
    
    Args:
        numeric_features: List of numeric feature names (defaults to NUMERIC_FEATURES)
        categorical_features: List of categorical feature names (defaults to CATEGORICAL_FEATURES)
        
    Returns:
        Snowpark ML Pipeline object
    """
    logger.info("Creating preprocessing pipeline")
    
    numeric_cols = numeric_features or NUMERIC_FEATURES
    categorical_cols = categorical_features or CATEGORICAL_FEATURES
    
    # Create preprocessing steps
    steps = []
    
    # Scale numeric features
    if numeric_cols:
        scaler = StandardScaler(
            input_cols=numeric_cols,
            output_cols=[f"{col}_SCALED" for col in numeric_cols]
        )
        steps.append(("scaler", scaler))
        logger.info(f"Added StandardScaler for columns: {numeric_cols}")
    
    # Encode categorical features
    if categorical_cols:
        encoder = OneHotEncoder(
            input_cols=categorical_cols,
            output_cols=[f"{col}_ENCODED" for col in categorical_cols],
            drop_input_cols=True,
            handle_unknown="keep"
        )
        steps.append(("encoder", encoder))
        logger.info(f"Added OneHotEncoder for columns: {categorical_cols}")
    
    # Create pipeline
    pipeline = Pipeline(steps=steps)
    logger.info("Preprocessing pipeline created successfully")
    
    return pipeline


def handle_missing_values(
    df: DataFrame,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "mode"
) -> DataFrame:
    """
    Handle missing values in the dataset.
    
    Args:
        df: Snowpark DataFrame
        numeric_strategy: Strategy for numeric columns ('mean', 'median', 'zero')
        categorical_strategy: Strategy for categorical columns ('mode', 'unknown')
        
    Returns:
        DataFrame with missing values handled
    """
    logger.info("Handling missing values")
    
    # Handle numeric features
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            if numeric_strategy == "mean":
                mean_val = df.select(F.mean(col)).collect()[0][0]
                df = df.fillna({col: mean_val})
            elif numeric_strategy == "median":
                median_val = df.select(F.median(col)).collect()[0][0]
                df = df.fillna({col: median_val})
            elif numeric_strategy == "zero":
                df = df.fillna({col: 0})
    
    # Handle categorical features
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            if categorical_strategy == "mode":
                mode_val = df.group_by(col).count().sort(F.col("COUNT").desc()).first()[0]
                df = df.fillna({col: mode_val})
            elif categorical_strategy == "unknown":
                df = df.fillna({col: "UNKNOWN"})
    
    logger.info("Missing values handled")
    return df


def get_feature_importance_query(
    model_name: str,
    database: str,
    schema: str
) -> str:
    """
    Generate SQL query to retrieve feature importance from a trained model.
    
    Args:
        model_name: Name of the model in Model Registry
        database: Database name
        schema: Schema name
        
    Returns:
        SQL query string
    """
    query = f"""
    SELECT 
        FEATURE_NAME,
        IMPORTANCE
    FROM TABLE(
        RESULT_SCAN(LAST_QUERY_ID(-1))
    )
    WHERE MODEL_NAME = '{model_name}'
    ORDER BY IMPORTANCE DESC
    """
    
    return query


# ============================================================================
# FEATURE VALIDATION
# ============================================================================

def validate_features(df: DataFrame) -> Dict[str, bool]:
    """
    Validate that all required features are present in the DataFrame.
    
    Args:
        df: Snowpark DataFrame
        
    Returns:
        Dictionary with validation results
    """
    logger.info("Validating features")
    
    validation_results = {
        "has_base_features": all(col in df.columns for col in BASE_FEATURES),
        "has_derived_features": all(col in df.columns for col in DERIVED_FEATURES),
        "has_target": TARGET_COLUMN in df.columns,
        "no_null_in_key": df.filter(F.col("LOAN_ID").is_null()).count() == 0
    }
    
    if not all(validation_results.values()):
        logger.warning(f"Feature validation failed: {validation_results}")
    else:
        logger.info("Feature validation passed")
    
    return validation_results


def get_feature_statistics(df: DataFrame) -> DataFrame:
    """
    Get summary statistics for all numeric features.
    
    Args:
        df: Snowpark DataFrame
        
    Returns:
        DataFrame with summary statistics
    """
    logger.info("Computing feature statistics")
    
    stats_df = df.select([
        F.col(col).alias(col) for col in NUMERIC_FEATURES if col in df.columns
    ]).describe()
    
    return stats_df
