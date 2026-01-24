"""
Model Training Utilities for Mortgage Lending Prediction

This module provides functions for training, evaluating, and managing machine learning
models for mortgage lending predictions using Snowflake ML infrastructure.

Features:
- XGBoost model training with class imbalance handling
- SHAP-based explainability (FR-20)
- Snowflake Model Registry integration
- Experiment tracking with Snowflake ML
"""

from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import numpy as np
from snowflake.snowpark import Session
from snowflake.ml.modeling.xgboost import XGBClassifier
from snowflake.ml.modeling.linear_model import LogisticRegression
from snowflake.ml.registry import Registry
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    classification_report,
    auc
)
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Model Configuration Constants
TARGET_COLUMN = 'MORTGAGERESPONSE'
POSITIVE_CLASS = 1  # 1 = Approved
NEGATIVE_CLASS = 0  # 0 = Denied
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ============================================================================
# Data Splitting Functions
# ============================================================================

def create_train_test_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Create stratified train-test split for mortgage prediction data.
    
    Args:
        df: Input DataFrame containing features and target
        target_col: Name of the target column
        test_size: Proportion of data to use for testing (default: 0.2)
        stratify: Whether to use stratified splitting to maintain class distribution
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
        
    Example:
        >>> X_train, X_test, y_train, y_test = create_train_test_split(df)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    stratify_param = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify_param
    )
    
    return X_train, X_test, y_train, y_test


def get_class_weights(y_train: pd.Series) -> Dict[str, float]:
    """
    Calculate class weights to handle imbalanced classes (78% Approve, 22% Deny).
    
    Uses inverse frequency weighting to balance class importance during training.
    
    Args:
        y_train: Training target labels
        
    Returns:
        Dictionary mapping class labels to their weights
        
    Example:
        >>> weights = get_class_weights(y_train)
        >>> # {'Approve': 0.64, 'Deny': 2.27}
    """
    class_counts = y_train.value_counts()
    total_samples = len(y_train)
    n_classes = len(class_counts)
    
    class_weights = {}
    for class_label, count in class_counts.items():
        weight = total_samples / (n_classes * count)
        class_weights[class_label] = weight
    
    return class_weights


# ============================================================================
# Model Training Functions
# ============================================================================

def train_baseline_model(
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> LogisticRegression:
    """
    Train a Logistic Regression baseline model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained LogisticRegression model
        
    Example:
        >>> baseline = train_baseline_model(X_train, y_train)
    """
    model = LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
        input_cols=list(X_train.columns),
        output_cols=['PREDICTION'],
        label_cols=[TARGET_COLUMN]
    )
    
    # Create training dataframe with target
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    
    model.fit(train_df)
    
    return model


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weights: Optional[Dict[str, float]] = None
) -> XGBClassifier:
    """
    Train XGBoost model with class weighting to handle imbalance (FR-09).
    
    Args:
        X_train: Training features
        y_train: Training labels
        class_weights: Optional dictionary of class weights for imbalance handling
        
    Returns:
        Trained XGBClassifier model
        
    Example:
        >>> weights = get_class_weights(y_train)
        >>> xgb_model = train_xgboost_model(X_train, y_train, weights)
    """
    if class_weights is None:
        class_weights = get_class_weights(y_train)
    
    # Convert class weights to sample weights
    sample_weights = y_train.map(class_weights).values
    
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric='auc',
        input_cols=list(X_train.columns),
        output_cols=['PREDICTION'],
        label_cols=[TARGET_COLUMN]
    )
    
    # Create training dataframe with target
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    
    # Fit with sample weights
    model.fit(train_df, sample_weight=sample_weights)
    
    return model


def hyperparameter_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Optional[Dict[str, List[Any]]] = None
) -> Tuple[XGBClassifier, Dict[str, Any]]:
    """
    Perform grid search hyperparameter tuning for XGBoost model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        param_grid: Dictionary of hyperparameters to search. If None, uses default grid.
        
    Returns:
        Tuple of (best_model, best_params)
        
    Example:
        >>> param_grid = {
        ...     'n_estimators': [50, 100, 200],
        ...     'max_depth': [3, 6, 9]
        ... }
        >>> best_model, best_params = hyperparameter_tuning(X_train, y_train, param_grid)
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
    
    # Get class weights
    class_weights = get_class_weights(y_train)
    sample_weights = y_train.map(class_weights).values
    
    base_model = XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric='auc',
        input_cols=list(X_train.columns),
        output_cols=['PREDICTION'],
        label_cols=[TARGET_COLUMN]
    )
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    # Create training dataframe with target
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    
    grid_search.fit(train_df, sample_weight=sample_weights)
    
    return grid_search.best_estimator_, grid_search.best_params_


# ============================================================================
# Model Evaluation Functions
# ============================================================================

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluate model performance with comprehensive metrics.
    
    Args:
        model: Trained model with predict and predict_proba methods
        X_test: Test features
        y_test: True test labels
        
    Returns:
        Dictionary containing accuracy, AUC-ROC, precision, recall, and F1 scores
        
    Example:
        >>> metrics = evaluate_model(model, X_test, y_test)
        >>> print(f"AUC: {metrics['auc_roc']:.4f}")
    """
    # Create test dataframe
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test
    
    # Get predictions
    predictions = model.predict(test_df)
    y_pred = predictions['PREDICTION'].values
    
    # Get prediction probabilities
    pred_proba = model.predict_proba(test_df)
    # Assuming binary classification, get probability of positive class
    y_proba = pred_proba.iloc[:, 1].values if pred_proba.shape[1] > 1 else pred_proba.iloc[:, 0].values
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba),
        'precision': precision_score(y_test, y_pred, pos_label=POSITIVE_CLASS),
        'recall': recall_score(y_test, y_pred, pos_label=POSITIVE_CLASS),
        'f1': f1_score(y_test, y_pred, pos_label=POSITIVE_CLASS)
    }
    
    return metrics


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Generate and plot confusion matrix visualization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Optional path to save the figure
        
    Returns:
        Matplotlib figure object
        
    Example:
        >>> fig = plot_confusion_matrix(y_test, predictions)
        >>> plt.show()
    """
    cm = confusion_matrix(y_true, y_pred, labels=[POSITIVE_CLASS, NEGATIVE_CLASS])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=[POSITIVE_CLASS, NEGATIVE_CLASS],
        yticklabels=[POSITIVE_CLASS, NEGATIVE_CLASS],
        ax=ax
    )
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix - Mortgage Prediction')
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=150)
    
    return fig


def plot_roc_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Generate and plot ROC curve.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class
        save_path: Optional path to save the figure
        
    Returns:
        Matplotlib figure object
        
    Example:
        >>> fig = plot_roc_curve(y_test, y_probabilities)
        >>> plt.show()
    """
    # Encode labels for ROC curve calculation
    y_true_encoded = (y_true == POSITIVE_CLASS).astype(int)
    
    fpr, tpr, thresholds = roc_curve(y_true_encoded, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve - Mortgage Prediction')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=150)
    
    return fig


def generate_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray
) -> str:
    """
    Generate detailed classification report with per-class metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        String containing formatted classification report
        
    Example:
        >>> report = generate_classification_report(y_test, predictions)
        >>> print(report)
    """
    report = classification_report(
        y_true,
        y_pred,
        labels=[POSITIVE_CLASS, NEGATIVE_CLASS],
        target_names=[POSITIVE_CLASS, NEGATIVE_CLASS]
    )
    
    return report


# ============================================================================
# SHAP Explainability Functions (FR-20)
# ============================================================================

def compute_shap_values(
    model: Any,
    X: pd.DataFrame
) -> shap.Explanation:
    """
    Calculate SHAP values using TreeExplainer for model interpretability (FR-20).
    
    Args:
        model: Trained tree-based model (XGBoost)
        X: Features to compute SHAP values for
        
    Returns:
        SHAP Explanation object containing values and base values
        
    Example:
        >>> shap_values = compute_shap_values(xgb_model, X_test)
    """
    # Extract the underlying sklearn/xgboost model
    underlying_model = model.to_sklearn() if hasattr(model, 'to_sklearn') else model
    
    explainer = shap.TreeExplainer(underlying_model)
    shap_values = explainer(X)
    
    return shap_values


def get_top_features(
    shap_values: shap.Explanation,
    feature_names: List[str],
    top_n: int = 5
) -> List[Tuple[str, float]]:
    """
    Get top N contributing features based on mean absolute SHAP values.
    
    Args:
        shap_values: SHAP Explanation object from compute_shap_values
        feature_names: List of feature names
        top_n: Number of top features to return (default: 5)
        
    Returns:
        List of tuples containing (feature_name, mean_abs_shap_value)
        
    Example:
        >>> top_features = get_top_features(shap_values, X_test.columns.tolist())
        >>> for feature, importance in top_features:
        ...     print(f"{feature}: {importance:.4f}")
    """
    # Calculate mean absolute SHAP values for each feature
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    
    # Create list of (feature, importance) tuples
    feature_importance = list(zip(feature_names, mean_abs_shap))
    
    # Sort by importance and return top N
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    return feature_importance[:top_n]


def explain_prediction(
    model: Any,
    X_single: pd.DataFrame,
    feature_names: List[str]
) -> Dict[str, Any]:
    """
    Explain a single prediction with feature contributions.
    
    Args:
        model: Trained model
        X_single: Single row DataFrame containing features for one prediction
        feature_names: List of feature names
        
    Returns:
        Dictionary containing prediction, probability, and feature contributions
        
    Example:
        >>> explanation = explain_prediction(model, X_test.iloc[[0]], X_test.columns.tolist())
        >>> print(f"Prediction: {explanation['prediction']}")
        >>> print(f"Top contributors: {explanation['top_contributors']}")
    """
    # Get prediction
    pred_df = X_single.copy()
    prediction = model.predict(pred_df)
    pred_proba = model.predict_proba(pred_df)
    
    # Compute SHAP values for this single instance
    shap_values = compute_shap_values(model, X_single)
    
    # Get feature contributions
    feature_contributions = list(zip(feature_names, shap_values.values[0]))
    feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    
    explanation = {
        'prediction': prediction['PREDICTION'].values[0],
        'probability': pred_proba.iloc[0].values,
        'base_value': shap_values.base_values[0],
        'feature_contributions': feature_contributions,
        'top_contributors': feature_contributions[:5]
    }
    
    return explanation


# ============================================================================
# Model Registry Functions
# ============================================================================

def log_model_to_registry(
    session: Session,
    model: Any,
    model_name: str,
    metrics: Dict[str, float],
    sample_input: pd.DataFrame,
    description: Optional[str] = None
) -> str:
    """
    Register model to Snowflake Model Registry.
    
    Args:
        session: Active Snowflake session
        model: Trained model to register
        model_name: Name for the registered model
        metrics: Dictionary of evaluation metrics
        sample_input: Sample input DataFrame for model signature
        description: Optional model description
        
    Returns:
        Model version identifier
        
    Example:
        >>> version = log_model_to_registry(
        ...     session, xgb_model, "mortgage_predictor",
        ...     metrics, X_test.head()
        ... )
    """
    registry = Registry(session)
    
    model_version = registry.log_model(
        model=model,
        model_name=model_name,
        version_name=None,  # Auto-generate version
        comment=description or f"Mortgage prediction model with AUC: {metrics.get('auc_roc', 0):.4f}",
        metrics=metrics,
        sample_input_data=sample_input
    )
    
    return model_version.version


def tag_model_version(
    session: Session,
    model_name: str,
    version: str,
    tags: Dict[str, str]
) -> None:
    """
    Add tags to a specific model version in the registry.
    
    Args:
        session: Active Snowflake session
        model_name: Name of the registered model
        version: Model version identifier
        tags: Dictionary of tag key-value pairs
        
    Example:
        >>> tag_model_version(
        ...     session, "mortgage_predictor", "v1",
        ...     {"stage": "production", "owner": "ml-team"}
        ... )
    """
    registry = Registry(session)
    model_ref = registry.get_model(model_name).version(version)
    
    for key, value in tags.items():
        model_ref.set_tag(key, value)


def get_model_for_inference(
    session: Session,
    model_name: str,
    version: Optional[str] = None
) -> Any:
    """
    Load model from registry for inference.
    
    Args:
        session: Active Snowflake session
        model_name: Name of the registered model
        version: Specific version to load. If None, loads latest version.
        
    Returns:
        Loaded model ready for inference
        
    Example:
        >>> model = get_model_for_inference(session, "mortgage_predictor")
        >>> predictions = model.predict(new_data)
    """
    registry = Registry(session)
    
    if version:
        model = registry.get_model(model_name).version(version).load()
    else:
        model = registry.get_model(model_name).default.load()
    
    return model


# ============================================================================
# Experiment Tracking Functions (FR-12)
# ============================================================================

def create_experiment(
    session: Session,
    name: str,
    description: Optional[str] = None
) -> str:
    """
    Create a new experiment for tracking model training runs (FR-12).
    
    Args:
        session: Active Snowflake session
        name: Name of the experiment
        description: Optional description of the experiment
        
    Returns:
        Experiment ID
        
    Example:
        >>> exp_id = create_experiment(
        ...     session, "mortgage_model_training",
        ...     "XGBoost model experiments with class imbalance handling"
        ... )
    """
    # Note: Using Snowflake ML experiment tracking
    # Implementation depends on Snowflake ML API version
    query = f"""
    CREATE EXPERIMENT IF NOT EXISTS {name}
    COMMENT = '{description or "Model training experiment"}'
    """
    
    try:
        session.sql(query).collect()
        return name
    except Exception as e:
        print(f"Error creating experiment: {e}")
        raise


def log_run(
    session: Session,
    experiment_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifacts: Optional[Dict[str, str]] = None
) -> str:
    """
    Log a training run to Snowflake Experiment Tracking (FR-12).
    
    Args:
        session: Active Snowflake session
        experiment_name: Name of the experiment to log to
        params: Dictionary of hyperparameters used
        metrics: Dictionary of evaluation metrics
        artifacts: Optional dictionary of artifact paths
        
    Returns:
        Run ID
        
    Example:
        >>> run_id = log_run(
        ...     session, "mortgage_model_training",
        ...     params={'n_estimators': 100, 'max_depth': 6},
        ...     metrics={'auc_roc': 0.85, 'f1': 0.78},
        ...     artifacts={'model_path': '/models/xgb_v1.pkl'}
        ... )
    """
    import json
    from datetime import datetime
    
    # Generate unique run ID
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Log parameters
    params_json = json.dumps(params)
    metrics_json = json.dumps(metrics)
    artifacts_json = json.dumps(artifacts) if artifacts else "{}"
    
    # Create run record (implementation depends on your experiment tracking setup)
    query = f"""
    INSERT INTO EXPERIMENT_RUNS (
        experiment_name, run_id, params, metrics, artifacts, created_at
    ) VALUES (
        '{experiment_name}',
        '{run_id}',
        PARSE_JSON('{params_json}'),
        PARSE_JSON('{metrics_json}'),
        PARSE_JSON('{artifacts_json}'),
        CURRENT_TIMESTAMP()
    )
    """
    
    try:
        session.sql(query).collect()
        print(f"Logged run {run_id} to experiment {experiment_name}")
        print(f"  Params: {params}")
        print(f"  Metrics: {metrics}")
        return run_id
    except Exception as e:
        print(f"Warning: Could not log run to experiment tracking: {e}")
        print("Ensure EXPERIMENT_RUNS table exists in your schema.")
        return run_id
