#!/usr/bin/env python3
"""
Model v3: Enhanced Features
Uses county-level risk features and interaction features for improved performance.

New features:
- County denial rate and risk tier
- Loan vs county average ratios
- Loan amount bins
- Loan type + purpose combinations
- Income/loan percentiles within county
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from snowflake.snowpark import Session
from snowflake.ml.registry import Registry

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, classification_report
)

import xgboost as xgb
import shap

# Configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_NAME = "MORTGAGE_LENDING_XGBOOST"
MODEL_VERSION = "v3_features"

# Enhanced feature sets
NUMERIC_COLS = [
    # Original numeric
    "APPLICANT_INCOME_000S", 
    "LOAN_AMOUNT_000S", 
    "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG", 
    "APPLICATION_MONTH", 
    "APPLICATION_DAY_OF_WEEK", 
    "APPLICATION_QUARTER",
    # New county features
    "COUNTY_DENIAL_RATE",
    "COUNTY_AVG_LOAN_AMOUNT",
    "COUNTY_AVG_INCOME",
    "COUNTY_AVG_LTI",
    # New relative features
    "LOAN_VS_COUNTY_AVG",
    "LOAN_VS_COUNTY_MEDIAN",
    "INCOME_VS_COUNTY_AVG",
    "INCOME_PERCENTILE_IN_COUNTY",
    "LOAN_PERCENTILE_IN_COUNTY",
    "LTI_VS_COUNTY_AVG"
]

CATEGORICAL_COLS = [
    "LOAN_TYPE_NAME", 
    "LOAN_PURPOSE_NAME",
    "LOAN_AMOUNT_BIN",
    "COUNTY_RISK_TIER"
]

# Target encode these high-cardinality columns
TARGET_ENCODE_COLS = ["COUNTY_NAME", "LOAN_TYPE_PURPOSE_COMBO"]


def target_encode(train_df, test_df, column, target_col, smoothing=10):
    """
    Apply target encoding with smoothing to handle rare categories.
    """
    global_mean = train_df[target_col].mean()
    
    # Calculate category statistics
    agg = train_df.groupby(column)[target_col].agg(['mean', 'count'])
    
    # Apply smoothing
    smoothed = (agg['mean'] * agg['count'] + global_mean * smoothing) / (agg['count'] + smoothing)
    
    # Map to train and test
    train_encoded = train_df[column].map(smoothed).fillna(global_mean)
    test_encoded = test_df[column].map(smoothed).fillna(global_mean)
    
    return train_encoded, test_encoded, smoothed.to_dict()


def main():
    print("=" * 60)
    print("MODEL v3: ENHANCED FEATURES")
    print("=" * 60)
    
    # Connect to Snowflake
    print("\n1. Connecting to Snowflake...")
    connection_params = {
        "account": os.environ.get("SNOWFLAKE_ACCOUNT"),
        "user": os.environ.get("SNOWFLAKE_USER"),
        "password": os.environ.get("SNOWFLAKE_PASSWORD"),
        "role": os.environ.get("SNOWFLAKE_ROLE", "ACCOUNTADMIN"),
        "warehouse": "COCO_ML_WH_M",
        "database": "COCO_MORTGAGE_LENDING_ML",
        "schema": "MODELS"
    }
    
    session = Session.builder.configs(connection_params).create()
    print(f"   Connected as: {session.get_current_user()}")
    
    # Load enhanced features
    print("\n2. Loading enhanced feature data...")
    df = session.table("FEATURES.MORTGAGE_FEATURES_ENHANCED").to_pandas()
    print(f"   Loaded {len(df):,} rows")
    print(f"   Columns: {len(df.columns)}")
    
    # Handle missing values
    print("\n3. Handling missing values...")
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    for col in CATEGORICAL_COLS + TARGET_ENCODE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # Prepare target
    y = df['MORTGAGERESPONSE'].astype(int)
    
    print(f"\n   Target distribution:")
    print(f"     Approved (1): {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)")
    print(f"     Denied (0): {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)")
    
    # Train/test split (before target encoding to prevent leakage)
    print("\n4. Splitting data...")
    train_idx, test_idx = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    train_df = df.loc[train_idx].copy()
    test_df = df.loc[test_idx].copy()
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]
    
    print(f"   Training set: {len(train_df):,}")
    print(f"   Test set: {len(test_df):,}")
    
    # Target encoding for high-cardinality columns
    print("\n5. Applying target encoding...")
    target_encodings = {}
    for col in TARGET_ENCODE_COLS:
        if col in train_df.columns:
            train_encoded, test_encoded, mapping = target_encode(
                train_df, test_df, col, 'MORTGAGERESPONSE'
            )
            train_df[f'{col}_ENCODED'] = train_encoded
            test_df[f'{col}_ENCODED'] = test_encoded
            target_encodings[col] = mapping
            print(f"   - {col}: {len(mapping)} categories encoded")
    
    # Update feature list with target-encoded columns
    numeric_cols_final = NUMERIC_COLS + [f'{col}_ENCODED' for col in TARGET_ENCODE_COLS if col in df.columns]
    
    # Preprocessing pipeline
    print("\n6. Preprocessing features...")
    X_train_numeric = train_df[numeric_cols_final].values
    X_test_numeric = test_df[numeric_cols_final].values
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    X_train_cat = categorical_transformer.fit_transform(train_df[CATEGORICAL_COLS])
    X_test_cat = categorical_transformer.transform(test_df[CATEGORICAL_COLS])
    
    # Combine numeric and categorical
    X_train_processed = np.hstack([X_train_numeric, X_train_cat])
    X_test_processed = np.hstack([X_test_numeric, X_test_cat])
    
    print(f"   Features after encoding: {X_train_processed.shape[1]}")
    print(f"     - Numeric: {len(numeric_cols_final)}")
    print(f"     - Categorical (one-hot): {X_train_cat.shape[1]}")
    
    # Get feature names
    ohe = categorical_transformer.named_steps['onehot']
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    all_feature_names = numeric_cols_final + cat_feature_names
    
    # Calculate class weights
    print("\n7. Training XGBoost model...")
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"   scale_pos_weight: {scale_pos_weight:.4f}")
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='auc'
    )
    
    model.fit(
        X_train_processed, y_train,
        eval_set=[(X_test_processed, y_test)],
        verbose=False
    )
    print("   Model trained successfully!")
    
    # Evaluate
    print("\n8. Evaluating model...")
    y_pred = model.predict(X_test_processed)
    y_proba = model.predict_proba(X_test_processed)[:, 1]
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
        "precision_deny": float(precision_score(y_test, y_pred, pos_label=0)),
        "recall_deny": float(recall_score(y_test, y_pred, pos_label=0)),
        "f1_deny": float(f1_score(y_test, y_pred, pos_label=0)),
        "num_features": int(X_train_processed.shape[1])
    }
    
    print("\n   " + "-" * 40)
    print("   MODEL PERFORMANCE")
    print("   " + "-" * 40)
    for k, v in metrics.items():
        target = ""
        if k == "auc_roc":
            target = " (target >= 0.85)"
        elif k == "precision_deny":
            target = " (target >= 0.70)"
        elif k == "recall_deny":
            target = " (target >= 0.65)"
        print(f"   {k}: {v:.4f}{target}" if isinstance(v, float) else f"   {k}: {v}")
    
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Deny', 'Approve']))
    
    # SHAP explanations
    print("\n9. Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_processed[:1000])
    
    shap_importance = np.abs(shap_values).mean(axis=0)
    top_features = pd.DataFrame({
        'feature': all_feature_names,
        'importance': shap_importance
    }).sort_values('importance', ascending=False).head(15)
    
    print("\n   Top 15 Features by SHAP Importance:")
    for i, row in top_features.iterrows():
        print(f"     {row['feature']}: {row['importance']:.4f}")
    
    # Register model
    print("\n10. Registering model in Snowflake Model Registry...")
    registry = Registry(
        session=session,
        database_name="COCO_MORTGAGE_LENDING_ML",
        schema_name="MODELS"
    )
    
    sample_input = pd.DataFrame(
        X_test_processed[:5], 
        columns=[f"feature_{i}" for i in range(X_test_processed.shape[1])]
    )
    
    model_ref = registry.log_model(
        model=model,
        model_name=MODEL_NAME,
        version_name=MODEL_VERSION,
        metrics=metrics,
        sample_input_data=sample_input,
        comment="XGBoost with enhanced county features, target encoding, and interaction features"
    )
    
    print(f"   Model registered: {MODEL_NAME} {MODEL_VERSION}")
    
    # Summary
    print("\n" + "=" * 60)
    print("MODEL v3 TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModel: {MODEL_NAME} {MODEL_VERSION}")
    print(f"Features: {metrics['num_features']}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Precision (Deny): {metrics['precision_deny']:.4f}")
    print(f"Recall (Deny): {metrics['recall_deny']:.4f}")
    
    # Target validation
    print("\n" + "-" * 40)
    print("TARGET VALIDATION")
    print("-" * 40)
    if metrics['auc_roc'] >= 0.85:
        print("✓ AUC-ROC >= 0.85: PASS")
    else:
        print(f"✗ AUC-ROC >= 0.85: FAIL ({metrics['auc_roc']:.4f})")
        
    if metrics['precision_deny'] >= 0.70:
        print("✓ Precision (Deny) >= 0.70: PASS")
    else:
        print(f"✗ Precision (Deny) >= 0.70: FAIL ({metrics['precision_deny']:.4f})")
        
    if metrics['recall_deny'] >= 0.65:
        print("✓ Recall (Deny) >= 0.65: PASS")
    else:
        print(f"✗ Recall (Deny) >= 0.65: FAIL ({metrics['recall_deny']:.4f})")
    
    session.close()
    print("\nSession closed.")


if __name__ == "__main__":
    main()
