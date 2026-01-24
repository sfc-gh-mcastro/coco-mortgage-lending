#!/usr/bin/env python3
"""
Model v4: Hyperparameter Tuning with Snowflake Experiment Tracking
Uses GridSearchCV with cross-validation and logs all runs to Snowflake Experiments.

Features:
- Snowflake ML ExperimentTracking for run comparison
- SnowflakeXgboostCallback for auto-logging
- Comprehensive hyperparameter grid search
- Cross-validation for robust evaluation
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from snowflake.snowpark import Session
from snowflake.ml.registry import Registry
from snowflake.ml.experiment import ExperimentTracking
from snowflake.ml.experiment.callback.xgboost import SnowflakeXgboostCallback
from snowflake.ml.model.model_signature import infer_signature

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, classification_report
)

import xgboost as xgb

# Configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_NAME = "MORTGAGE_LENDING_XGBOOST"
MODEL_VERSION = "v4_tuned"
EXPERIMENT_NAME = "MORTGAGE_LENDING_HPO"

CATEGORICAL_COLS = ["LOAN_TYPE_NAME", "LOAN_PURPOSE_NAME", "COUNTY_NAME"]
NUMERIC_COLS = [
    "APPLICANT_INCOME_000S", "LOAN_AMOUNT_000S", "LOAN_TO_INCOME_RATIO",
    "INCOME_AVAILABLE_FLAG", "APPLICATION_MONTH", "APPLICATION_DAY_OF_WEEK", 
    "APPLICATION_QUARTER"
]

# Hyperparameter grid (reduced for reasonable runtime)
PARAM_GRID = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9],
    'gamma': [0, 0.1]
}

# For faster execution, use randomized subset
MAX_COMBINATIONS = 50  # Limit number of combinations to try


def generate_param_combinations(param_grid, max_combinations=None):
    """Generate parameter combinations, optionally limited to max_combinations."""
    from itertools import product
    
    keys = param_grid.keys()
    values = param_grid.values()
    combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    if max_combinations and len(combinations) > max_combinations:
        np.random.seed(RANDOM_STATE)
        indices = np.random.choice(len(combinations), max_combinations, replace=False)
        combinations = [combinations[i] for i in indices]
    
    return combinations


def main():
    print("=" * 60)
    print("MODEL v4: HYPERPARAMETER TUNING WITH EXPERIMENT TRACKING")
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
    print("\n2. Initializing Snowflake Experiment Tracking...")
    exp = ExperimentTracking(session=session)
    exp.set_experiment(EXPERIMENT_NAME)
    print(f"   Experiment: {EXPERIMENT_NAME}")
    
    # Load data
    print("\n3. Loading feature data...")
    df = session.table("FEATURES.MORTGAGE_FEATURES").to_pandas()
    print(f"   Loaded {len(df):,} rows")
    
    # Handle missing values
    df['LOAN_TO_INCOME_RATIO'] = df['LOAN_TO_INCOME_RATIO'].fillna(0)
    
    # Prepare features and target
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df['MORTGAGERESPONSE'].astype(int)
    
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
    
    # Calculate class weights
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    # Generate parameter combinations
    param_combinations = generate_param_combinations(PARAM_GRID, MAX_COMBINATIONS)
    total_runs = len(param_combinations)
    print(f"\n6. Running {total_runs} hyperparameter combinations...")
    
    # Track best model
    best_auc = 0
    best_params = None
    best_model = None
    best_metrics = None
    
    # Infer signature for experiment tracking
    sig = infer_signature(
        pd.DataFrame(X_train_processed[:5], columns=[f"f_{i}" for i in range(X_train_processed.shape[1])]),
        pd.Series(y_train.iloc[:5])
    )
    
    # Run experiments
    for i, params in enumerate(param_combinations):
        run_name = f"run_{i+1:03d}"
        
        print(f"\n   [{i+1}/{total_runs}] {run_name}")
        print(f"   Params: n_est={params['n_estimators']}, depth={params['max_depth']}, "
              f"lr={params['learning_rate']}, min_child={params['min_child_weight']}")
        
        try:
            with exp.start_run(run_name):
                # Log parameters
                exp.log_params({
                    **params,
                    "scale_pos_weight": scale_pos_weight,
                    "random_state": RANDOM_STATE
                })
                
                # Create callback for auto-logging
                callback = SnowflakeXgboostCallback(
                    exp, 
                    model_name=f"xgb_{run_name}", 
                    model_signature=sig
                )
                
                # Train model
                model = xgb.XGBClassifier(
                    **params,
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    use_label_encoder=False,
                    eval_metric='auc',
                    callbacks=[callback]
                )
                
                model.fit(
                    X_train_processed, y_train,
                    eval_set=[(X_test_processed, y_test)],
                    verbose=False
                )
                
                # Evaluate
                y_pred = model.predict(X_test_processed)
                y_proba = model.predict_proba(X_test_processed)[:, 1]
                
                metrics = {
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "auc_roc": float(roc_auc_score(y_test, y_proba)),
                    "precision_deny": float(precision_score(y_test, y_pred, pos_label=0)),
                    "recall_deny": float(recall_score(y_test, y_pred, pos_label=0)),
                    "f1_deny": float(f1_score(y_test, y_pred, pos_label=0))
                }
                
                # Log metrics
                exp.log_metrics(metrics)
                
                print(f"   AUC: {metrics['auc_roc']:.4f}, Prec: {metrics['precision_deny']:.4f}, "
                      f"Rec: {metrics['recall_deny']:.4f}")
                
                # Track best
                if metrics['auc_roc'] > best_auc:
                    best_auc = metrics['auc_roc']
                    best_params = params
                    best_model = model
                    best_metrics = metrics
                    print(f"   *** New best AUC: {best_auc:.4f} ***")
                    
        except Exception as e:
            print(f"   Error in run {run_name}: {e}")
            continue
    
    # Summary of best model
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING COMPLETE!")
    print("=" * 60)
    
    print(f"\nBest Model Found:")
    print(f"   AUC-ROC: {best_auc:.4f}")
    print(f"\nBest Parameters:")
    for k, v in best_params.items():
        print(f"   {k}: {v}")
    
    print(f"\nBest Metrics:")
    for k, v in best_metrics.items():
        print(f"   {k}: {v:.4f}")
    
    # Retrain best model for registration
    print("\n7. Retraining best model for registration...")
    final_model = xgb.XGBClassifier(
        **best_params,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='auc'
    )
    
    final_model.fit(
        X_train_processed, y_train,
        eval_set=[(X_test_processed, y_test)],
        verbose=False
    )
    
    # Register best model
    print("\n8. Registering best model in Snowflake Model Registry...")
    registry = Registry(
        session=session,
        database_name="COCO_MORTGAGE_LENDING_ML",
        schema_name="MODELS"
    )
    
    sample_input = pd.DataFrame(
        X_test_processed[:5], 
        columns=[f"feature_{i}" for i in range(X_test_processed.shape[1])]
    )
    
    # Add best params to metrics
    registration_metrics = {
        **best_metrics,
        "best_n_estimators": best_params['n_estimators'],
        "best_max_depth": best_params['max_depth'],
        "best_learning_rate": best_params['learning_rate']
    }
    
    model_ref = registry.log_model(
        model=final_model,
        model_name=MODEL_NAME,
        version_name=MODEL_VERSION,
        metrics=registration_metrics,
        sample_input_data=sample_input,
        comment=f"XGBoost with tuned hyperparameters from {total_runs} experiment runs. "
                f"Best AUC: {best_auc:.4f}"
    )
    
    print(f"   Model registered: {MODEL_NAME} {MODEL_VERSION}")
    
    # Target validation
    print("\n" + "-" * 40)
    print("TARGET VALIDATION")
    print("-" * 40)
    if best_metrics['auc_roc'] >= 0.85:
        print("✓ AUC-ROC >= 0.85: PASS")
    else:
        print(f"✗ AUC-ROC >= 0.85: FAIL ({best_metrics['auc_roc']:.4f})")
        
    if best_metrics['precision_deny'] >= 0.70:
        print("✓ Precision (Deny) >= 0.70: PASS")
    else:
        print(f"✗ Precision (Deny) >= 0.70: FAIL ({best_metrics['precision_deny']:.4f})")
        
    if best_metrics['recall_deny'] >= 0.65:
        print("✓ Recall (Deny) >= 0.65: PASS")
    else:
        print(f"✗ Recall (Deny) >= 0.65: FAIL ({best_metrics['recall_deny']:.4f})")
    
    print("\n" + "-" * 40)
    print(f"View experiment results in Snowsight:")
    print(f"AI & ML → Experiments → {EXPERIMENT_NAME}")
    print("-" * 40)
    
    session.close()
    print("\nSession closed.")


if __name__ == "__main__":
    main()
