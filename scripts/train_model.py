#!/usr/bin/env python3
"""
Model Training and Registration Script
Trains XGBoost model and registers it in Snowflake Model Registry
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from snowflake.snowpark import Session
from snowflake.ml.registry import Registry

# Sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight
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

CATEGORICAL_COLS = ["LOAN_TYPE_NAME", "LOAN_PURPOSE_NAME", "COUNTY_NAME"]
NUMERIC_COLS = [
    "APPLICANT_INCOME_000S", "LOAN_AMOUNT_000S", "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG", "APPLICATION_MONTH", "APPLICATION_DAY_OF_WEEK", 
    "APPLICATION_QUARTER"
]

def main():
    print("=" * 60)
    print("MORTGAGE LENDING MODEL TRAINING")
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
    print(f"   Database: {session.get_current_database()}")
    
    # Load data
    print("\n2. Loading feature data...")
    df = session.table("FEATURES.MORTGAGE_FEATURES").to_pandas()
    print(f"   Loaded {len(df):,} rows")
    
    # Handle missing values
    df['LOAN_TO_INCOME_RATIO'] = df['LOAN_TO_INCOME_RATIO'].fillna(0)
    
    # Prepare features and target
    print("\n3. Preparing features...")
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df['MORTGAGERESPONSE'].astype(int)
    
    print(f"   Target distribution:")
    print(f"     Approved (1): {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)")
    print(f"     Denied (0): {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)")
    
    # Train/test split
    print("\n4. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Training set: {len(X_train):,}")
    print(f"   Test set: {len(X_test):,}")
    
    # Preprocessing pipeline
    print("\n5. Preprocessing features...")
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value=0))
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, NUMERIC_COLS),
        ('cat', categorical_transformer, CATEGORICAL_COLS)
    ])
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    print(f"   Features after encoding: {X_train_processed.shape[1]}")
    
    # Get feature names
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    all_feature_names = NUMERIC_COLS + cat_feature_names
    
    # Calculate class weights
    print("\n6. Calculating class weights for imbalance...")
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"   scale_pos_weight: {scale_pos_weight:.4f}")
    
    # Train XGBoost
    print("\n7. Training XGBoost model...")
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
        "f1_deny": float(f1_score(y_test, y_pred, pos_label=0))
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
        print(f"   {k}: {v:.4f}{target}")
    
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Deny', 'Approve']))
    
    # SHAP explanations
    print("9. Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_processed[:1000])  # Sample for speed
    
    shap_importance = np.abs(shap_values).mean(axis=0)
    top_features = pd.DataFrame({
        'feature': all_feature_names,
        'importance': shap_importance
    }).sort_values('importance', ascending=False).head(10)
    
    print("\n   Top 10 Features by SHAP Importance:")
    for _, row in top_features.iterrows():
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
        version_name="v1",
        metrics=metrics,
        sample_input_data=sample_input,
        comment="XGBoost model for mortgage lending prediction with class imbalance handling"
    )
    
    print(f"   Model registered: {MODEL_NAME} v1")
    
    # Verify registration
    print("\n11. Verifying model registration...")
    models = registry.show_models()
    print(f"   Models in registry: {len(models)}")
    
    # Test inference
    print("\n12. Testing inference from registry...")
    loaded_model = registry.get_model(MODEL_NAME).version("v1")
    test_pred = loaded_model.run(sample_input, function_name="predict")
    print(f"   Test predictions: {test_pred['output_feature_0'].tolist()}")
    
    # Summary
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModel: {MODEL_NAME} v1")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Registered in: COCO_MORTGAGE_LENDING_ML.MODELS")
    
    # Check if targets met
    print("\n" + "-" * 40)
    print("TARGET VALIDATION")
    print("-" * 40)
    targets_met = True
    if metrics['auc_roc'] >= 0.85:
        print("✓ AUC-ROC >= 0.85: PASS")
    else:
        print(f"✗ AUC-ROC >= 0.85: FAIL ({metrics['auc_roc']:.4f})")
        targets_met = False
        
    if metrics['precision_deny'] >= 0.70:
        print("✓ Precision (Deny) >= 0.70: PASS")
    else:
        print(f"✗ Precision (Deny) >= 0.70: FAIL ({metrics['precision_deny']:.4f})")
        targets_met = False
        
    if metrics['recall_deny'] >= 0.65:
        print("✓ Recall (Deny) >= 0.65: PASS")
    else:
        print(f"✗ Recall (Deny) >= 0.65: FAIL ({metrics['recall_deny']:.4f})")
        targets_met = False
    
    print("-" * 40)
    if targets_met:
        print("ALL TARGETS MET!")
    else:
        print("Some targets not met - model may need tuning")
    
    session.close()
    print("\nSession closed.")

if __name__ == "__main__":
    main()
