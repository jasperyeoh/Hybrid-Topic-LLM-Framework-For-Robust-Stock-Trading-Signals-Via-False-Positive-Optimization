#!/usr/bin/env python3
"""
Step 3: Optimized Machine Learning Classification
Addresses overfitting and weak signals with regularization, feature selection, and ensemble methods.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Will skip XGBoost models.")

# File paths (using relative paths for cross-platform compatibility)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
# Use v2 data with multi-dimensional sentiment features
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "classification_results_optimized.csv")
RESULTS_TABLE_PATH = os.path.join(DATA_DIR, "results_table_optimized.txt")

# Data split dates
TRAIN_START = "2008-08-08"
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-02"
TEST_END = "2016-07-01"

def load_data():
    """Load processed data with sentiment scores."""
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"✓ Loaded {len(df)} rows")
    return df

def advanced_feature_engineering(df):
    """Advanced Feature Engineering with all optimizations."""
    print("\n" + "=" * 60)
    print("🚀 Advanced Feature Engineering (Optimized)")
    print("=" * 60)
    
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Sentiment Trend Features
    print("\n[Priority 1] Sentiment Trend Features...")
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_MA14'] = df['Sentiment_Score'].rolling(window=14, min_periods=1).mean()  # NEW
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    df['Sentiment_Change'] = df['Sentiment_Score'].diff()  # NEW: Day-to-day change
    print("  ✓ Added: MA3, MA7, MA14, Vol, Change")
    
    # v2: Additional sentiment trend features if available
    if 'Expectation_Gap' in df.columns:
        df['Expectation_Gap_MA7'] = df['Expectation_Gap'].rolling(window=7, min_periods=1).mean()
        df['Relevance_Impact_Interaction'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
        print("  ✓ Added v2 features: Expectation_Gap_MA7, Relevance_Impact_Interaction")
    
    # Market Momentum
    print("\n[Priority 3] Market Momentum Features...")
    df['Market_Lag1'] = df['Label']
    df['Market_Lag2'] = df['Label'].shift(1)  # NEW: 2-day momentum
    print("  ✓ Added: Lag1, Lag2")
    
    # Topic-Sentiment Interactions
    print("\n[Priority 2] Topic-Sentiment Interaction Features...")
    interaction_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_Interaction'
        df[col_name] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(col_name)
    print(f"  ✓ Added: {len(interaction_cols)} interaction features")
    
    # NEW: Topic Trend Features (rolling average of topics)
    print("\n[NEW] Topic Trend Features...")
    topic_trend_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_MA7'
        df[col_name] = df[f'Topic_{i}'].rolling(window=7, min_periods=1).mean()
        topic_trend_cols.append(col_name)
    print(f"  ✓ Added: {len(topic_trend_cols)} topic trend features")
    
    # Create Target
    df['Target_NextDay'] = df['Label'].shift(-1)
    
    print("\n" + "-" * 60)
    print("✅ Feature Engineering Complete")
    print("-" * 60)
    # Count v2 features
    v2_count = 0
    if 'Relevance_Score' in df.columns:
        v2_count = 3  # Relevance, Impact, Expectation_Gap
        if 'Expectation_Gap_MA7' in df.columns:
            v2_count += 1
        if 'Relevance_Impact_Interaction' in df.columns:
            v2_count += 1
    
    total_base = 5 + 2 + len(interaction_cols) + len(topic_trend_cols) + 10 + 1
    total_with_v2 = total_base + v2_count - 1  # -1 because Sentiment_Score is already counted
    
    print(f"📊 Total Features: {total_with_v2}")
    print(f"   - Sentiment Trend: 5 features")
    if v2_count > 0:
        print(f"   - v2 Sentiment Features: {v2_count} features")
    print(f"   - Market Momentum: 2 features")
    print(f"   - Topic-Sentiment Interactions: {len(interaction_cols)} features")
    print(f"   - Topic Trends: {len(topic_trend_cols)} features")
    print(f"   - Original Topics: 10 features")
    print(f"   - Original Sentiment: 1 feature")
    print("-" * 60)
    
    return df, interaction_cols, topic_trend_cols

def split_data(df, feature_cols):
    """Split data with proper cleaning."""
    print("\nSplitting data by date...")
    print("⚠️  Using Day T features to predict Day T+1 labels")
    
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    print(f"  Rows after cleaning: {len(df_clean)} (removed {len(df) - len(df_clean)} rows with NaN)")
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    print(f"Training set: {len(train_df)} rows")
    print(f"Test set: {len(test_df)} rows")
    
    return train_df, test_df

def prepare_optimized_features(train_df, test_df, interaction_cols, topic_trend_cols):
    """Prepare optimized features with feature selection."""
    print("\n[Optimized] Preparing optimized features...")
    
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    
    # Base sentiment features
    sentiment_base = ['Sentiment_Score', 'Sentiment_MA3', 'Sentiment_MA7', 'Sentiment_MA14', 'Sentiment_Vol', 'Sentiment_Change']
    
    # v2: Add multi-dimensional sentiment features if available
    v2_features = []
    if 'Relevance_Score' in train_df.columns:
        v2_features.extend(['Relevance_Score', 'Impact_Score', 'Expectation_Gap'])
        if 'Expectation_Gap_MA7' in train_df.columns:
            v2_features.append('Expectation_Gap_MA7')
        if 'Relevance_Impact_Interaction' in train_df.columns:
            v2_features.append('Relevance_Impact_Interaction')
        print("  ✓ Including v2 multi-dimensional sentiment features")
    
    # All features
    feature_cols = (
        sentiment_base +
        v2_features +
        ['Market_Lag1', 'Market_Lag2'] +
        interaction_cols +
        topic_trend_cols +
        topic_cols
    )
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    # Feature scaling (important for regularization)
    print("  Applying feature scaling...")
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    # Feature selection: Keep top K features based on F-statistic
    print("  Applying feature selection (top 20 features)...")
    selector = SelectKBest(f_classif, k=min(20, len(feature_cols)))
    train_X_selected = selector.fit_transform(train_X_scaled, train_y)
    test_X_selected = selector.transform(test_X_scaled)
    
    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
    print(f"  Selected {len(selected_features)} features:")
    for feat in selected_features[:10]:
        print(f"    - {feat}")
    if len(selected_features) > 10:
        print(f"    ... and {len(selected_features) - 10} more")
    
    return train_X_selected, test_X_selected, selected_features

def train_and_evaluate_optimized(model_name, model, train_X, train_y, test_X, test_y):
    """Train and evaluate with detailed metrics."""
    print(f"\n  Training {model_name}...")
    model.fit(train_X, train_y)
    
    train_pred = model.predict(train_X)
    test_pred = model.predict(test_X)
    test_proba = model.predict_proba(test_X)[:, 1]
    
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    
    # Calculate overfitting gap
    overfitting_gap = train_acc - test_acc
    
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    print(f"  Overfitting Gap: {overfitting_gap:.4f} {'⚠️' if overfitting_gap > 0.1 else '✓'}")
    
    return {
        'model_name': model_name,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'test_auc': test_auc,
        'overfitting_gap': overfitting_gap,
        'predictions': test_pred,
        'probabilities': test_proba
    }

def main():
    print("=" * 60)
    print("Step 3: Optimized Machine Learning Classification")
    print("=" * 60)
    print("Focus: Reduce overfitting, improve generalization")
    print("=" * 60)
    
    # Load and engineer features
    df = load_data()
    df, interaction_cols, topic_trend_cols = advanced_feature_engineering(df)
    
    # Prepare feature columns
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    feature_cols = (
        ['Sentiment_Score', 'Sentiment_MA3', 'Sentiment_MA7', 'Sentiment_MA14', 'Sentiment_Vol', 'Sentiment_Change'] +
        ['Market_Lag1', 'Market_Lag2'] +
        interaction_cols +
        topic_trend_cols +
        topic_cols
    )
    
    # Split data
    train_df, test_df = split_data(df, feature_cols)
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    print(f"\nLabel distribution:")
    print(f"  Training: {sum(train_y==0)} (0) vs {sum(train_y==1)} (1)")
    print(f"  Test: {sum(test_y==0)} (0) vs {sum(test_y==1)} (1)")
    
    # Prepare optimized features
    train_X_opt, test_X_opt, selected_features = prepare_optimized_features(
        train_df, test_df, interaction_cols, topic_trend_cols
    )
    
    results = []
    
    # 1. Regularized Logistic Regression (NEW - should generalize better)
    print("\n" + "=" * 60)
    print("[1/4] Regularized Logistic Regression (NEW)")
    print("=" * 60)
    
    lr_l1 = LogisticRegression(penalty='l1', C=0.1, solver='liblinear', random_state=42, max_iter=1000)
    result_lr_l1 = train_and_evaluate_optimized(
        "Logistic Regression (L1 Regularized)",
        lr_l1, train_X_opt, train_y, test_X_opt, test_y
    )
    results.append(result_lr_l1)
    
    lr_l2 = LogisticRegression(penalty='l2', C=0.1, solver='lbfgs', random_state=42, max_iter=1000)
    result_lr_l2 = train_and_evaluate_optimized(
        "Logistic Regression (L2 Regularized)",
        lr_l2, train_X_opt, train_y, test_X_opt, test_y
    )
    results.append(result_lr_l2)
    
    # 2. Regularized Random Forest (reduced complexity)
    print("\n" + "=" * 60)
    print("[2/4] Regularized Random Forest")
    print("=" * 60)
    
    rf_reg = RandomForestClassifier(
        n_estimators=50,  # Reduced from 100
        max_depth=5,      # Limit depth to reduce overfitting
        min_samples_split=20,  # Require more samples to split
        min_samples_leaf=10,   # Require more samples in leaf
        max_features='sqrt',   # Limit features per tree
        random_state=42,
        n_jobs=-1
    )
    result_rf_reg = train_and_evaluate_optimized(
        "Random Forest (Regularized)",
        rf_reg, train_X_opt, train_y, test_X_opt, test_y
    )
    results.append(result_rf_reg)
    
    # 3. Regularized XGBoost
    if XGBOOST_AVAILABLE:
        print("\n" + "=" * 60)
        print("[3/4] Regularized XGBoost")
        print("=" * 60)
        
        xgb_reg = xgb.XGBClassifier(
            n_estimators=50,      # Reduced
            max_depth=3,          # Shallow trees
            learning_rate=0.1,
            subsample=0.8,        # Row sampling
            colsample_bytree=0.8, # Feature sampling
            reg_alpha=0.1,        # L1 regularization
            reg_lambda=1.0,       # L2 regularization
            random_state=42,
            n_jobs=-1
        )
        result_xgb_reg = train_and_evaluate_optimized(
            "XGBoost (Regularized)",
            xgb_reg, train_X_opt, train_y, test_X_opt, test_y
        )
        results.append(result_xgb_reg)
        
        # Feature importance
        print(f"\n  📊 Top 10 Feature Importance:")
        feature_importance = pd.DataFrame({
            'feature': selected_features,
            'importance': xgb_reg.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for idx, row in feature_importance.head(10).iterrows():
            print(f"    {row['feature']:35s} {row['importance']:.4f}")
    
    # 4. Ensemble: Combine best models
    print("\n" + "=" * 60)
    print("[4/4] Ensemble Method (Voting)")
    print("=" * 60)
    
    from sklearn.ensemble import VotingClassifier
    
    # Use top 3 models for ensemble
    ensemble_models = [
        ('lr_l2', lr_l2),
        ('rf_reg', rf_reg),
    ]
    if XGBOOST_AVAILABLE:
        ensemble_models.append(('xgb_reg', xgb_reg))
    
    ensemble = VotingClassifier(estimators=ensemble_models, voting='soft')
    result_ensemble = train_and_evaluate_optimized(
        "Ensemble (Voting Classifier)",
        ensemble, train_X_opt, train_y, test_X_opt, test_y
    )
    results.append(result_ensemble)
    
    # Print results
    print("\n" + "=" * 60)
    print("Optimized Results Summary")
    print("=" * 60)
    
    results_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'Train Acc': f"{r['train_accuracy']:.4f}",
            'Test Acc': f"{r['test_accuracy']:.4f}",
            'Test AUC': f"{r['test_auc']:.4f}",
            'Overfitting': f"{r['overfitting_gap']:.4f}"
        }
        for r in results
    ])
    
    print("\n" + results_df.to_string(index=False))
    
    # Find best model
    best_model = max(results, key=lambda x: x['test_auc'])
    print(f"\n{'=' * 60}")
    print(f"🏆 Best Model: {best_model['model_name']}")
    print(f"  Test Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"  Test AUC: {best_model['test_auc']:.4f}")
    print(f"  Overfitting Gap: {best_model['overfitting_gap']:.4f}")
    print(f"{'=' * 60}")
    
    # Save results
    detailed_results = []
    for r in results:
        detailed_results.append({
            'Model': r['model_name'],
            'Train_Accuracy': r['train_accuracy'],
            'Test_Accuracy': r['test_accuracy'],
            'Test_AUC': r['test_auc'],
            'Overfitting_Gap': r['overfitting_gap']
        })
    
    results_output = pd.DataFrame(detailed_results)
    results_output.to_csv(OUTPUT_PATH, index=False)
    
    with open(RESULTS_TABLE_PATH, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Optimized Classification Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"\n✓ Results saved to: {OUTPUT_PATH}")
    print(f"✓ Results table saved to: {RESULTS_TABLE_PATH}")
    
    print("\n" + "=" * 60)
    print("✓ Optimization complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

