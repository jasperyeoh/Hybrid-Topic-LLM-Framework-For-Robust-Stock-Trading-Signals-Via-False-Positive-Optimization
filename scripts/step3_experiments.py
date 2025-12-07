#!/usr/bin/env python3
"""
Step 3: Comprehensive Experiment Suite
Tests multiple optimization strategies with full tracking.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')

# Import experiment tracker
import sys
sys.path.append('${PROJECT_ROOT}')
from experiment_tracker import save_experiment, print_comparison

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# File paths
INPUT_PATH = "${PROJECT_ROOT}/data/processed_with_sentiment.csv"

# Data split dates
TRAIN_START = "2008-08-08"
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-02"
TEST_END = "2016-07-01"

def load_and_prepare_data():
    """Load data and prepare all features."""
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Advanced features
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_MA14'] = df['Sentiment_Score'].rolling(window=14, min_periods=1).mean()
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    df['Sentiment_Change'] = df['Sentiment_Score'].diff()
    
    df['Market_Lag1'] = df['Label']
    df['Market_Lag2'] = df['Label'].shift(1)
    
    interaction_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_Interaction'
        df[col_name] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(col_name)
    
    topic_trend_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_MA7'
        df[col_name] = df[f'Topic_{i}'].rolling(window=7, min_periods=1).mean()
        topic_trend_cols.append(col_name)
    
    df['Target_NextDay'] = df['Label'].shift(-1)
    
    # Feature columns
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    feature_cols = (
        ['Sentiment_Score', 'Sentiment_MA3', 'Sentiment_MA7', 'Sentiment_MA14', 'Sentiment_Vol', 'Sentiment_Change'] +
        ['Market_Lag1', 'Market_Lag2'] +
        interaction_cols +
        topic_trend_cols +
        topic_cols
    )
    
    # Clean data
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    
    # Split
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    return train_X, test_X, train_y, test_y, feature_cols

def experiment_1_ultra_simple():
    """Experiment 1: Ultra-simple model with top 5 features only."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: Ultra-Simple Model (Top 5 Features Only)")
    print("=" * 80)
    
    train_X, test_X, train_y, test_y, feature_cols = load_and_prepare_data()
    
    # Feature selection: Top 5 only
    selector = SelectKBest(f_classif, k=5)
    train_X_sel = selector.fit_transform(train_X, train_y)
    test_X_sel = selector.transform(test_X)
    
    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
    print(f"Selected features: {selected_features}")
    
    # Strong regularization
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X_sel)
    test_X_scaled = scaler.transform(test_X_sel)
    
    lr = LogisticRegression(C=0.01, penalty='l2', max_iter=2000, random_state=42)
    lr.fit(train_X_scaled, train_y)
    
    train_pred = lr.predict(train_X_scaled)
    test_pred = lr.predict(test_X_scaled)
    test_proba = lr.predict_proba(test_X_scaled)[:, 1]
    
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    overfitting = train_acc - test_acc
    
    print(f"\nResults:")
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    print(f"  Overfitting Gap: {overfitting:.4f}")
    
    save_experiment(
        "Ultra-Simple (Top 5 Features + Strong L2)",
        {
            'features': 'Top 5 (SelectKBest)',
            'model': 'LogisticRegression',
            'C': 0.01,
            'regularization': 'L2 (strong)',
            'feature_count': 5
        },
        {
            'best_model': 'LogisticRegression',
            'best_auc': float(test_auc),
            'best_accuracy': float(test_acc),
            'overfitting_gap': float(overfitting),
            'train_accuracy': float(train_acc)
        },
        "Minimal features, maximum regularization to test if simplicity helps"
    )
    
    return test_auc

def experiment_2_tplus2_prediction():
    """Experiment 2: Predict T+2 instead of T+1."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Predict Day T+2 (instead of T+1)")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Same feature engineering
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Market_Lag1'] = df['Label']
    
    interaction_cols = []
    for i in range(1, 11):
        df[f'Topic_{i}_Interaction'] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(f'Topic_{i}_Interaction')
    
    # T+2 target
    df['Target_Tplus2'] = df['Label'].shift(-2)
    
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    feature_cols = ['Sentiment_Score', 'Sentiment_MA7', 'Market_Lag1'] + interaction_cols + topic_cols
    
    df_clean = df.dropna(subset=feature_cols + ['Target_Tplus2']).copy()
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_Tplus2'].values.astype(int)
    test_y = test_df['Target_Tplus2'].values.astype(int)
    
    # Scale and select
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    selector = SelectKBest(f_classif, k=15)
    train_X_sel = selector.fit_transform(train_X_scaled, train_y)
    test_X_sel = selector.transform(test_X_scaled)
    
    # Regularized XGBoost
    if XGBOOST_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1
        )
        xgb_model.fit(train_X_sel, train_y)
        
        test_pred = xgb_model.predict(test_X_sel)
        test_proba = xgb_model.predict_proba(test_X_sel)[:, 1]
        
        train_pred = xgb_model.predict(train_X_sel)
        
        train_acc = accuracy_score(train_y, train_pred)
        test_acc = accuracy_score(test_y, test_pred)
        test_auc = roc_auc_score(test_y, test_proba)
        overfitting = train_acc - test_acc
        
        print(f"\nResults:")
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  Overfitting Gap: {overfitting:.4f}")
        
        save_experiment(
            "T+2 Prediction (XGBoost Regularized)",
            {
                'prediction_window': 'T+2',
                'model': 'XGBoost',
                'features': 'Top 15',
                'regularization': 'L1+L2'
            },
            {
                'best_model': 'XGBoost',
                'best_auc': float(test_auc),
                'best_accuracy': float(test_acc),
                'overfitting_gap': float(overfitting),
                'train_accuracy': float(train_acc)
            },
            "Testing if 2-day prediction window is easier than 1-day"
        )
        
        return test_auc
    
    return 0.0

def experiment_3_stacking():
    """Experiment 3: Stacking ensemble."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Stacking Ensemble")
    print("=" * 80)
    
    train_X, test_X, train_y, test_y, feature_cols = load_and_prepare_data()
    
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    selector = SelectKBest(f_classif, k=20)
    train_X_sel = selector.fit_transform(train_X_scaled, train_y)
    test_X_sel = selector.transform(test_X_scaled)
    
    # Base models
    base_models = [
        ('lr', LogisticRegression(C=0.1, penalty='l2', max_iter=1000, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_split=20, random_state=42, n_jobs=-1))
    ]
    
    if XGBOOST_AVAILABLE:
        base_models.append(('xgb', xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=-1)))
    
    # Stacking
    stacking = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(C=0.1, max_iter=1000),
        cv=5,
        n_jobs=-1
    )
    
    stacking.fit(train_X_sel, train_y)
    
    train_pred = stacking.predict(train_X_sel)
    test_pred = stacking.predict(test_X_sel)
    test_proba = stacking.predict_proba(test_X_sel)[:, 1]
    
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    overfitting = train_acc - test_acc
    
    print(f"\nResults:")
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    print(f"  Overfitting Gap: {overfitting:.4f}")
    
    save_experiment(
        "Stacking Ensemble",
        {
            'model': 'StackingClassifier',
            'base_models': [m[0] for m in base_models],
            'final_estimator': 'LogisticRegression',
            'cv': 5,
            'features': 'Top 20'
        },
        {
            'best_model': 'Stacking',
            'best_auc': float(test_auc),
            'best_accuracy': float(test_acc),
            'overfitting_gap': float(overfitting),
            'train_accuracy': float(train_acc)
        },
        "Stacking ensemble with cross-validation"
    )
    
    return test_auc

def experiment_4_geopolitical_focus():
    """Experiment 4: Focus on geopolitical risk features only."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Geopolitical Risk Focus")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Only geopolitical features (based on feature importance)
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Market_Lag1'] = df['Label']
    
    # Focus on high-importance topics: 2, 6, 8, 9, 10
    geo_topics = [2, 6, 8, 9, 10]
    geo_features = ['Sentiment_Score', 'Sentiment_MA7', 'Market_Lag1']
    
    for i in geo_topics:
        df[f'Topic_{i}_Interaction'] = df[f'Topic_{i}'] * df['Sentiment_Score']
        geo_features.extend([f'Topic_{i}', f'Topic_{i}_Interaction'])
    
    df['Target_NextDay'] = df['Label'].shift(-1)
    df_clean = df.dropna(subset=geo_features + ['Target_NextDay']).copy()
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    train_X = train_df[geo_features].values
    test_X = test_df[geo_features].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    if XGBOOST_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1
        )
        xgb_model.fit(train_X_scaled, train_y)
        
        test_pred = xgb_model.predict(test_X_scaled)
        test_proba = xgb_model.predict_proba(test_X_scaled)[:, 1]
        train_pred = xgb_model.predict(train_X_scaled)
        
        train_acc = accuracy_score(train_y, train_pred)
        test_acc = accuracy_score(test_y, test_pred)
        test_auc = roc_auc_score(test_y, test_proba)
        overfitting = train_acc - test_acc
        
        print(f"\nGeopolitical Features Used: {geo_features}")
        print(f"Results:")
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  Overfitting Gap: {overfitting:.4f}")
        
        save_experiment(
            "Geopolitical Risk Focus",
            {
                'features': 'Geopolitical topics only (2,6,8,9,10)',
                'feature_count': len(geo_features),
                'model': 'XGBoost',
                'focus': 'High-importance topics only'
            },
            {
                'best_model': 'XGBoost',
                'best_auc': float(test_auc),
                'best_accuracy': float(test_acc),
                'overfitting_gap': float(overfitting),
                'train_accuracy': float(train_acc)
            },
            "Focus only on high-importance geopolitical risk topics"
        )
        
        return test_auc
    
    return 0.0

def experiment_5_hyperparameter_tuning():
    """Experiment 5: Hyperparameter tuning on best model."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 5: Hyperparameter Tuning (XGBoost)")
    print("=" * 80)
    
    train_X, test_X, train_y, test_y, feature_cols = load_and_prepare_data()
    
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    selector = SelectKBest(f_classif, k=20)
    train_X_sel = selector.fit_transform(train_X_scaled, train_y)
    test_X_sel = selector.transform(test_X_scaled)
    
    if XGBOOST_AVAILABLE:
        # Grid search
        param_grid = {
            'max_depth': [2, 3, 4],
            'learning_rate': [0.05, 0.1, 0.15],
            'n_estimators': [50, 100],
            'reg_alpha': [0.1, 0.5, 1.0]
        }
        
        print("  Running grid search (this may take a while)...")
        xgb_base = xgb.XGBClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(
            xgb_base, param_grid, cv=5, scoring='roc_auc',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(train_X_sel, train_y)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"\n  Best Parameters: {best_params}")
        print(f"  Best CV Score: {grid_search.best_score_:.4f}")
        
        test_pred = best_model.predict(test_X_sel)
        test_proba = best_model.predict_proba(test_X_sel)[:, 1]
        train_pred = best_model.predict(train_X_sel)
        
        train_acc = accuracy_score(train_y, train_pred)
        test_acc = accuracy_score(test_y, test_pred)
        test_auc = roc_auc_score(test_y, test_proba)
        overfitting = train_acc - test_acc
        
        print(f"\nResults:")
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  Overfitting Gap: {overfitting:.4f}")
        
        save_experiment(
            "Hyperparameter Tuned XGBoost",
            {
                'model': 'XGBoost',
                'tuning': 'GridSearchCV',
                'best_params': best_params,
                'cv_folds': 5,
                'features': 'Top 20'
            },
            {
                'best_model': 'XGBoost (Tuned)',
                'best_auc': float(test_auc),
                'best_accuracy': float(test_acc),
                'overfitting_gap': float(overfitting),
                'train_accuracy': float(train_acc),
                'best_cv_score': float(grid_search.best_score_)
            },
            "Grid search optimization on XGBoost"
        )
        
        return test_auc
    
    return 0.0

def main():
    print("=" * 80)
    print("Comprehensive Experiment Suite")
    print("=" * 80)
    print("Testing multiple optimization strategies with full tracking")
    print("=" * 80)
    
    results_summary = {}
    
    # Run all experiments
    try:
        results_summary['Experiment_1_Ultra_Simple'] = experiment_1_ultra_simple()
    except Exception as e:
        print(f"Experiment 1 failed: {e}")
        results_summary['Experiment_1_Ultra_Simple'] = 0.0
    
    try:
        results_summary['Experiment_2_Tplus2'] = experiment_2_tplus2_prediction()
    except Exception as e:
        print(f"Experiment 2 failed: {e}")
        results_summary['Experiment_2_Tplus2'] = 0.0
    
    try:
        results_summary['Experiment_3_Stacking'] = experiment_3_stacking()
    except Exception as e:
        print(f"Experiment 3 failed: {e}")
        results_summary['Experiment_3_Stacking'] = 0.0
    
    try:
        results_summary['Experiment_4_Geopolitical'] = experiment_4_geopolitical_focus()
    except Exception as e:
        print(f"Experiment 4 failed: {e}")
        results_summary['Experiment_4_Geopolitical'] = 0.0
    
    try:
        results_summary['Experiment_5_Hyperparameter_Tuning'] = experiment_5_hyperparameter_tuning()
    except Exception as e:
        print(f"Experiment 5 failed: {e}")
        results_summary['Experiment_5_Hyperparameter_Tuning'] = 0.0
    
    # Print summary
    print("\n" + "=" * 80)
    print("Experiment Summary")
    print("=" * 80)
    for exp_name, auc in sorted(results_summary.items(), key=lambda x: x[1], reverse=True):
        print(f"  {exp_name:40s} AUC: {auc:.4f}")
    
    # Print comparison table
    print_comparison()
    
    print("\n" + "=" * 80)
    print("✓ All experiments completed and logged!")
    print("=" * 80)

if __name__ == "__main__":
    main()

