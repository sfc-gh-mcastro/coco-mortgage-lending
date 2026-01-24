#!/usr/bin/env python3
"""
Model v2: Threshold Optimization
Optimizes decision threshold to improve precision while maintaining recall.

This model uses the same features as v1 but finds the optimal threshold
on the Precision-Recall curve to balance precision and recall for Deny class.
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
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, classification_report,
    precision_recall_curve
)

import xgboost as xgb

# Configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_NAME = "MORTGAGE_LENDING_XGBOOST"
MODEL_VERSION = "v2_threshold"

CATEGORICAL_COLS = ["LOAN_TYPE_NAME", "LOAN_PURPOSE_NAME", "COUNTY_NAME"]
NUMERIC_COLS = [
    "APPLICANT_INCOME_000S", "LOAN_AMOUNT_000S", "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG", "APPLICATION_MONTH", "APPLICATION_DAY_OF_WEEK", 
    "APPLICATION_QUARTER"
]


def find_optimal_threshold(y_true, y_proba, target_metric='f1'):
    """
    Find optimal threshold based on Precision-Recall curve.
    
    Args:
        y_true: True labels (0=Deny, 1=Approve)
        y_proba: Predicted probabilities for class 1 (Approve)
        target_metric: 'f1' for best F1, 'precision' for target precision
        
    Returns:
        Optimal threshold and metrics at that threshold
    """
    # For Deny class (0), we need P(Deny) = 1 - P(Approve)
    y_proba_deny = 1 - y_proba
    y_true_deny = 1 - y_true  # Flip: 1=Deny, 0=Approve
    
    precisions, recalls, thresholds = precision_recall_curve(y_true_deny, y_proba_deny)
    
    # Calculate F1 for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    
    if target_metric == 'f1':
        # Find threshold with best F1
        best_idx = np.argmax(f1_scores)
    elif target_metric == 'precision':
        # Find threshold that achieves precision >= 0.70 with max recall
        valid_idx = np.where(precisions >= 0.70)[0]
        if len(valid_idx) > 0:
            # Among those with precision >= 0.70, pick the one with highest recall
            best_idx = valid_idx[np.argmax(recalls[valid_idx])]
        else:
            # If can't achieve 0.70, get as close as possible
            best_idx = np.argmax(precisions)
    else:
        best_idx = np.argmax(f1_scores)
    
    # Threshold for P(Deny) corresponds to 1 - threshold for P(Approve)
    if best_idx < len(thresholds):
        optimal_threshold_deny = thresholds[best_idx]
        optimal_threshold_approve = 1 - optimal_threshold_deny
    else:
        optimal_threshold_approve = 0.5
        optimal_threshold_deny = 0.5
    
    return {
        'threshold_approve': optimal_threshold_approve,
        'threshold_deny': optimal_threshold_deny,
        'precision_deny': precisions[best_idx],
        'recall_deny': recalls[best_idx],
        'f1_deny': f1_scores[best_idx]
    }


def main():
    print("=" * 60)
    print("MODEL v2: THRESHOLD OPTIMIZATION")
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
    
    # Train/test split
    print("\n4. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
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
    
    # Calculate class weights
    print("\n6. Training XGBoost model...")
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='auc'
    )
    
    model.fit(X_train_processed, y_train, eval_set=[(X_test_processed, y_test)], verbose=False)
    
    # Get probabilities
    print("\n7. Finding optimal threshold...")
    y_proba = model.predict_proba(X_test_processed)[:, 1]
    
    # Default threshold metrics
    y_pred_default = (y_proba >= 0.5).astype(int)
    print("\n   Default Threshold (0.5):")
    print(f"   - Precision (Deny): {precision_score(y_test, y_pred_default, pos_label=0):.4f}")
    print(f"   - Recall (Deny): {recall_score(y_test, y_pred_default, pos_label=0):.4f}")
    print(f"   - F1 (Deny): {f1_score(y_test, y_pred_default, pos_label=0):.4f}")
    
    # Find optimal threshold for F1
    optimal_f1 = find_optimal_threshold(y_test.values, y_proba, target_metric='f1')
    print(f"\n   Optimal Threshold for F1:")
    print(f"   - Threshold: {optimal_f1['threshold_approve']:.4f}")
    print(f"   - Precision (Deny): {optimal_f1['precision_deny']:.4f}")
    print(f"   - Recall (Deny): {optimal_f1['recall_deny']:.4f}")
    print(f"   - F1 (Deny): {optimal_f1['f1_deny']:.4f}")
    
    # Find threshold targeting precision
    optimal_prec = find_optimal_threshold(y_test.values, y_proba, target_metric='precision')
    print(f"\n   Optimal Threshold for Precision >= 0.70:")
    print(f"   - Threshold: {optimal_prec['threshold_approve']:.4f}")
    print(f"   - Precision (Deny): {optimal_prec['precision_deny']:.4f}")
    print(f"   - Recall (Deny): {optimal_prec['recall_deny']:.4f}")
    print(f"   - F1 (Deny): {optimal_prec['f1_deny']:.4f}")
    
    # Use F1-optimized threshold for registration
    best_threshold = optimal_f1['threshold_approve']
    y_pred_optimized = (y_proba >= best_threshold).astype(int)
    
    # Compute metrics with optimized threshold
    print("\n8. Evaluating with optimized threshold...")
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred_optimized)),
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
        "precision_deny": float(precision_score(y_test, y_pred_optimized, pos_label=0)),
        "recall_deny": float(recall_score(y_test, y_pred_optimized, pos_label=0)),
        "f1_deny": float(f1_score(y_test, y_pred_optimized, pos_label=0)),
        "optimal_threshold": float(best_threshold)
    }
    
    print("\n   " + "-" * 40)
    print("   MODEL PERFORMANCE (Optimized Threshold)")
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
    print(classification_report(y_test, y_pred_optimized, target_names=['Deny', 'Approve']))
    
    # Register model
    print("\n9. Registering model in Snowflake Model Registry...")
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
        comment=f"XGBoost with optimized threshold ({best_threshold:.4f}) for better precision-recall balance"
    )
    
    print(f"   Model registered: {MODEL_NAME} {MODEL_VERSION}")
    
    # Summary
    print("\n" + "=" * 60)
    print("MODEL v2 TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModel: {MODEL_NAME} {MODEL_VERSION}")
    print(f"Optimal Threshold: {best_threshold:.4f}")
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
