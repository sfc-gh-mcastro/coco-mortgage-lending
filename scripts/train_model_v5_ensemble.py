#!/usr/bin/env python3
"""
Model v5: Full Ensemble
Combines all improvements from v2, v3, and v4:
- Enhanced county features (v3)
- Tuned hyperparameters (v4)
- Optimized decision threshold (v2)

This is the final production-ready model.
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
from snowflake.ml.experiment import ExperimentTracking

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
import shap

# Configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_NAME = "MORTGAGE_LENDING_XGBOOST"
MODEL_VERSION = "v5_ensemble"
EXPERIMENT_NAME = "MORTGAGE_LENDING_ENSEMBLE"

# Best hyperparameters from v4 (update after running v4)
BEST_PARAMS = {
    'n_estimators': 300,
    'max_depth': 6,
    'learning_rate': 0.05,
    'min_child_weight': 3,
    'subsample': 0.9,
    'colsample_bytree': 0.8,
    'gamma': 0.1
}

# Enhanced feature sets from v3
NUMERIC_COLS = [
    # Original numeric
    "APPLICANT_INCOME_000S", 
    "LOAN_AMOUNT_000S", 
    "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG", 
    "APPLICATION_MONTH", 
    "APPLICATION_DAY_OF_WEEK", 
    "APPLICATION_QUARTER",
    # County features
    "COUNTY_DENIAL_RATE",
    "COUNTY_AVG_LOAN_AMOUNT",
    "COUNTY_AVG_INCOME",
    "COUNTY_AVG_LTI",
    # Relative features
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

TARGET_ENCODE_COLS = ["COUNTY_NAME", "LOAN_TYPE_PURPOSE_COMBO"]


def target_encode(train_df, test_df, column, target_col, smoothing=10):
    """Apply target encoding with smoothing."""
    global_mean = train_df[target_col].mean()
    agg = train_df.groupby(column)[target_col].agg(['mean', 'count'])
    smoothed = (agg['mean'] * agg['count'] + global_mean * smoothing) / (agg['count'] + smoothing)
    train_encoded = train_df[column].map(smoothed).fillna(global_mean)
    test_encoded = test_df[column].map(smoothed).fillna(global_mean)
    return train_encoded, test_encoded, smoothed.to_dict()


def find_optimal_threshold(y_true, y_proba, target_metric='f1'):
    """Find optimal threshold for Deny class."""
    y_proba_deny = 1 - y_proba
    y_true_deny = 1 - y_true
    
    precisions, recalls, thresholds = precision_recall_curve(y_true_deny, y_proba_deny)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    
    if target_metric == 'f1':
        best_idx = np.argmax(f1_scores)
    elif target_metric == 'precision':
        valid_idx = np.where(precisions >= 0.70)[0]
        if len(valid_idx) > 0:
            best_idx = valid_idx[np.argmax(recalls[valid_idx])]
        else:
            best_idx = np.argmax(precisions)
    else:
        best_idx = np.argmax(f1_scores)
    
    if best_idx < len(thresholds):
        optimal_threshold_approve = 1 - thresholds[best_idx]
    else:
        optimal_threshold_approve = 0.5
    
    return {
        'threshold': optimal_threshold_approve,
        'precision_deny': precisions[best_idx],
        'recall_deny': recalls[best_idx],
        'f1_deny': f1_scores[best_idx]
    }


def main():
    print("=" * 60)
    print("MODEL v5: FULL ENSEMBLE (Features + Tuning + Threshold)")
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
    
    # Initialize Experiment Tracking
    print("\n2. Initializing Experiment Tracking...")
    exp = ExperimentTracking(session=session)
    exp.set_experiment(EXPERIMENT_NAME)
    
    # Load enhanced features (from v3)
    print("\n3. Loading enhanced feature data...")
    df = session.table("FEATURES.MORTGAGE_FEATURES_ENHANCED").to_pandas()
    print(f"   Loaded {len(df):,} rows with enhanced features")
    
    # Handle missing values
    print("\n4. Handling missing values...")
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    for col in CATEGORICAL_COLS + TARGET_ENCODE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    y = df['MORTGAGERESPONSE'].astype(int)
    
    print(f"\n   Target distribution:")
    print(f"     Approved (1): {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)")
    print(f"     Denied (0): {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)")
    
    # Train/test split
    print("\n5. Splitting data...")
    train_idx, test_idx = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    train_df = df.loc[train_idx].copy()
    test_df = df.loc[test_idx].copy()
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]
    
    # Target encoding
    print("\n6. Applying target encoding...")
    for col in TARGET_ENCODE_COLS:
        if col in train_df.columns:
            train_encoded, test_encoded, _ = target_encode(
                train_df, test_df, col, 'MORTGAGERESPONSE'
            )
            train_df[f'{col}_ENCODED'] = train_encoded
            test_df[f'{col}_ENCODED'] = test_encoded
    
    numeric_cols_final = NUMERIC_COLS + [f'{col}_ENCODED' for col in TARGET_ENCODE_COLS if col in df.columns]
    
    # Preprocessing
    print("\n7. Preprocessing features...")
    X_train_numeric = train_df[numeric_cols_final].values
    X_test_numeric = test_df[numeric_cols_final].values
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    X_train_cat = categorical_transformer.fit_transform(train_df[CATEGORICAL_COLS])
    X_test_cat = categorical_transformer.transform(test_df[CATEGORICAL_COLS])
    
    X_train_processed = np.hstack([X_train_numeric, X_train_cat])
    X_test_processed = np.hstack([X_test_numeric, X_test_cat])
    
    print(f"   Total features: {X_train_processed.shape[1]}")
    
    # Get feature names
    ohe = categorical_transformer.named_steps['onehot']
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    all_feature_names = numeric_cols_final + cat_feature_names
    
    # Class weights
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    # Train with best hyperparameters (from v4)
    print("\n8. Training with tuned hyperparameters...")
    print(f"   Using params: {BEST_PARAMS}")
    
    with exp.start_run("final_ensemble_model"):
        exp.log_params({
            **BEST_PARAMS,
            "scale_pos_weight": scale_pos_weight,
            "num_features": X_train_processed.shape[1],
            "model_type": "XGBoost + EnhancedFeatures + ThresholdOpt"
        })
        
        model = xgb.XGBClassifier(
            **BEST_PARAMS,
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
        
        # Get probabilities
        y_proba = model.predict_proba(X_test_processed)[:, 1]
        
        # Find optimal threshold (from v2)
        print("\n9. Finding optimal threshold...")
        optimal = find_optimal_threshold(y_test.values, y_proba, target_metric='f1')
        best_threshold = optimal['threshold']
        print(f"   Optimal threshold: {best_threshold:.4f}")
        
        # Apply optimized threshold
        y_pred_optimized = (y_proba >= best_threshold).astype(int)
        
        # Compute final metrics
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred_optimized)),
            "auc_roc": float(roc_auc_score(y_test, y_proba)),
            "precision_deny": float(precision_score(y_test, y_pred_optimized, pos_label=0)),
            "recall_deny": float(recall_score(y_test, y_pred_optimized, pos_label=0)),
            "f1_deny": float(f1_score(y_test, y_pred_optimized, pos_label=0)),
            "optimal_threshold": float(best_threshold),
            "num_features": int(X_train_processed.shape[1])
        }
        
        exp.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        
        print("\n   " + "-" * 40)
        print("   FINAL MODEL PERFORMANCE")
        print("   " + "-" * 40)
        for k, v in metrics.items():
            target = ""
            if k == "auc_roc":
                target = " (target >= 0.85)"
            elif k == "precision_deny":
                target = " (target >= 0.70)"
            elif k == "recall_deny":
                target = " (target >= 0.65)"
            if isinstance(v, float):
                print(f"   {k}: {v:.4f}{target}")
            else:
                print(f"   {k}: {v}")
        
        print("\n   Classification Report:")
        print(classification_report(y_test, y_pred_optimized, target_names=['Deny', 'Approve']))
    
    # SHAP explanations
    print("\n10. Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_processed[:1000])
    
    shap_importance = np.abs(shap_values).mean(axis=0)
    top_features = pd.DataFrame({
        'feature': all_feature_names,
        'importance': shap_importance
    }).sort_values('importance', ascending=False).head(15)
    
    print("\n   Top 15 Features by SHAP Importance:")
    for _, row in top_features.iterrows():
        print(f"     {row['feature']}: {row['importance']:.4f}")
    
    # Register model
    print("\n11. Registering model in Snowflake Model Registry...")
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
        comment="Production model: Enhanced features + Tuned hyperparameters + Optimized threshold"
    )
    
    print(f"   Model registered: {MODEL_NAME} {MODEL_VERSION}")
    
    # Final summary
    print("\n" + "=" * 60)
    print("MODEL v5 ENSEMBLE TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModel: {MODEL_NAME} {MODEL_VERSION}")
    print(f"Features: {metrics['num_features']}")
    print(f"Threshold: {metrics['optimal_threshold']:.4f}")
    print(f"\nPerformance:")
    print(f"   AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"   Precision (Deny): {metrics['precision_deny']:.4f}")
    print(f"   Recall (Deny): {metrics['recall_deny']:.4f}")
    print(f"   F1 (Deny): {metrics['f1_deny']:.4f}")
    
    # Target validation
    print("\n" + "-" * 40)
    print("TARGET VALIDATION")
    print("-" * 40)
    all_passed = True
    
    if metrics['auc_roc'] >= 0.85:
        print("✓ AUC-ROC >= 0.85: PASS")
    else:
        print(f"✗ AUC-ROC >= 0.85: FAIL ({metrics['auc_roc']:.4f})")
        all_passed = False
        
    if metrics['precision_deny'] >= 0.70:
        print("✓ Precision (Deny) >= 0.70: PASS")
    else:
        print(f"✗ Precision (Deny) >= 0.70: FAIL ({metrics['precision_deny']:.4f})")
        all_passed = False
        
    if metrics['recall_deny'] >= 0.65:
        print("✓ Recall (Deny) >= 0.65: PASS")
    else:
        print(f"✗ Recall (Deny) >= 0.65: FAIL ({metrics['recall_deny']:.4f})")
        all_passed = False
    
    print("-" * 40)
    if all_passed:
        print("🎉 ALL TARGETS MET! Model ready for production.")
    else:
        print("Some targets not met - consider additional tuning.")
    
    print("\n" + "-" * 40)
    print("Next Steps:")
    print("1. Review experiment results in Snowsight")
    print(f"   AI & ML → Experiments → {EXPERIMENT_NAME}")
    print("2. Compare all model versions in Model Registry")
    print("3. Set default version for production use")
    print("-" * 40)
    
    session.close()
    print("\nSession closed.")


if __name__ == "__main__":
    main()
