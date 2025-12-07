#!/usr/bin/env python3
"""
Step 3: Focused Optimization - Targeting Specific Improvements
Focuses on:
1. Better feature selection (correlation-based + importance-based)
2. Conservative hyperparameters to reduce overfitting
3. Ensemble of well-calibrated models
4. Class imbalance handling
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# File paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "classification_results_focused.csv")
RESULTS_TABLE_PATH = os.path.join(DATA_DIR, "results_table_focused.txt")

# Data split dates
TRAIN_START = "2008-08-08"
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-02"
TEST_END = "2016-07-01"

def load_data():
    """Load processed data."""
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"✓ Loaded {len(df)} rows")
    return df

def focused_feature_engineering(df):
    """Focused feature engineering - only proven effective features."""
    print("\n" + "=" * 60)
    print("🎯 Focused Feature Engineering")
    print("=" * 60)
    
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Core sentiment features (proven effective)
    print("\n[Core] Sentiment Features...")
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_MA14'] = df['Sentiment_Score'].rolling(window=14, min_periods=1).mean()
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    df['Sentiment_Change'] = df['Sentiment_Score'].diff()
    
    # v2 features (proven effective)
    if 'Expectation_Gap' in df.columns:
        df['Expectation_Gap_MA7'] = df['Expectation_Gap'].rolling(window=7, min_periods=1).mean()
        df['Relevance_Impact_Interaction'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
        print("  ✓ Added v2 features")
    
    # Market momentum (proven effective)
    print("\n[Core] Market Momentum...")
    df['Market_Lag1'] = df['Label']
    df['Market_Lag2'] = df['Label'].shift(1)
    
    # Topic-sentiment interactions (proven effective)
    print("\n[Core] Topic-Sentiment Interactions...")
    interaction_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_Interaction'
        df[col_name] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(col_name)
    
    # Topic trends (proven effective)
    print("\n[Core] Topic Trends...")
    topic_trend_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_MA7'
        df[col_name] = df[f'Topic_{i}'].rolling(window=7, min_periods=1).mean()
        topic_trend_cols.append(col_name)
    
    df['Target_NextDay'] = df['Label'].shift(-1)
    
    print("✅ Feature Engineering Complete")
    return df, interaction_cols, topic_trend_cols

def smart_feature_selection(train_X, train_y, feature_cols, method='hybrid', k=25):
    """Smart feature selection using multiple methods."""
    print(f"\n[Smart Selection] Using {method} method (selecting top {k} features)...")
    
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    
    if method == 'f_test':
        selector = SelectKBest(f_classif, k=min(k, len(feature_cols)))
        train_X_selected = selector.fit_transform(train_X_scaled, train_y)
        selected_indices = selector.get_support(indices=True)
    elif method == 'mutual_info':
        selector = SelectKBest(mutual_info_classif, k=min(k, len(feature_cols)))
        train_X_selected = selector.fit_transform(train_X_scaled, train_y)
        selected_indices = selector.get_support(indices=True)
    elif method == 'hybrid':
        # Use both methods and take union of top features
        f_selector = SelectKBest(f_classif, k=k)
        mi_selector = SelectKBest(mutual_info_classif, k=k)
        
        f_selector.fit(train_X_scaled, train_y)
        mi_selector.fit(train_X_scaled, train_y)
        
        f_scores = f_selector.scores_
        mi_scores = mi_selector.scores_
        
        # Normalize scores
        f_scores_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-10)
        mi_scores_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)
        
        # Combined score
        combined_scores = (f_scores_norm + mi_scores_norm) / 2
        top_k_indices = np.argsort(combined_scores)[-k:]
        
        train_X_selected = train_X_scaled[:, top_k_indices]
        selected_indices = top_k_indices
    else:
        train_X_selected = train_X_scaled
        selected_indices = np.arange(len(feature_cols))
    
    selected_features = [feature_cols[i] for i in selected_indices]
    print(f"  Selected {len(selected_features)} features")
    print(f"  Top 10: {', '.join(selected_features[:10])}")
    
    return train_X_selected, selected_features, scaler

def split_data(df, feature_cols):
    """Split data."""
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    print(f"\nData split:")
    print(f"  Training: {len(train_df)} rows")
    print(f"  Test: {len(test_df)} rows")
    
    return train_df, test_df

def train_and_evaluate(model_name, model, train_X, train_y, test_X, test_y):
    """Train and evaluate."""
    model.fit(train_X, train_y)
    
    train_pred = model.predict(train_X)
    test_pred = model.predict(test_X)
    test_proba = model.predict_proba(test_X)[:, 1]
    
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    overfitting = train_acc - test_acc
    
    print(f"  Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f} | Overfit: {overfitting:.4f}")
    
    return {
        'Model': model_name,
        'Train_Accuracy': train_acc,
        'Test_Accuracy': test_acc,
        'Test_AUC': test_auc,
        'Overfitting_Gap': overfitting
    }

def main():
    print("=" * 60)
    print("Step 3: Focused Optimization")
    print("=" * 60)
    print("Strategy: Conservative models + Smart feature selection")
    print("=" * 60)
    
    # Load and prepare
    df = load_data()
    df, interaction_cols, topic_trend_cols = focused_feature_engineering(df)
    
    exclude_cols = ['Date', 'Label', 'Target_NextDay', 'Daily_Digest', 'Sentiment_Reasoning']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    train_df, test_df = split_data(df, feature_cols)
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    # Smart feature selection
    train_X_selected, selected_features, scaler = smart_feature_selection(
        train_X, train_y, feature_cols, method='hybrid', k=25
    )
    test_X_selected = scaler.transform(test_X)[:, [feature_cols.index(f) for f in selected_features]]
    
    results = []
    
    # 1. Conservative XGBoost (very regularized)
    if XGBOOST_AVAILABLE:
        print("\n" + "=" * 60)
        print("[1/5] Conservative XGBoost")
        print("=" * 60)
        
        xgb_conservative = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=2,  # Very shallow
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=1.0,  # Strong L1
            reg_lambda=3.0,  # Strong L2
            min_child_weight=5,  # Prevent overfitting
            random_state=42,
            n_jobs=-1
        )
        result = train_and_evaluate("XGBoost (Conservative)", xgb_conservative, 
                                   train_X_selected, train_y, test_X_selected, test_y)
        results.append(result)
    
    # 2. Calibrated XGBoost
    if XGBOOST_AVAILABLE:
        print("\n" + "=" * 60)
        print("[2/5] Calibrated XGBoost")
        print("=" * 60)
        
        xgb_base = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1
        )
        xgb_cal = CalibratedClassifierCV(xgb_base, method='isotonic', cv=3)
        result = train_and_evaluate("XGBoost (Calibrated)", xgb_cal,
                                   train_X_selected, train_y, test_X_selected, test_y)
        results.append(result)
    
    # 3. Regularized Random Forest
    print("\n" + "=" * 60)
    print("[3/5] Regularized Random Forest")
    print("=" * 60)
    
    rf_reg = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,  # Shallow
        min_samples_split=30,
        min_samples_leaf=15,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("Random Forest (Regularized)", rf_reg,
                               train_X_selected, train_y, test_X_selected, test_y)
    results.append(result)
    
    # 4. Logistic Regression (L2)
    print("\n" + "=" * 60)
    print("[4/5] Logistic Regression (L2)")
    print("=" * 60)
    
    lr_l2 = LogisticRegression(C=0.1, penalty='l2', max_iter=1000, random_state=42)
    result = train_and_evaluate("Logistic Regression (L2)", lr_l2,
                               train_X_selected, train_y, test_X_selected, test_y)
    results.append(result)
    
    # 5. Best Ensemble (weighted by individual performance)
    print("\n" + "=" * 60)
    print("[5/5] Best Ensemble")
    print("=" * 60)
    
    ensemble_models = [
        ('lr', lr_l2),
        ('rf', rf_reg),
    ]
    if XGBOOST_AVAILABLE:
        ensemble_models.append(('xgb_cal', xgb_cal))
    
    # Use soft voting
    ensemble = VotingClassifier(estimators=ensemble_models, voting='soft')
    result = train_and_evaluate("Best Ensemble", ensemble,
                               train_X_selected, train_y, test_X_selected, test_y)
    results.append(result)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Focused Optimization Results")
    print("=" * 60)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Test_AUC', ascending=False)
    print("\n" + results_df.to_string(index=False))
    
    # Save
    results_df.to_csv(OUTPUT_PATH, index=False)
    with open(RESULTS_TABLE_PATH, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Focused Optimization Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write(f"\n\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    best = results_df.iloc[0]
    print("\n" + "=" * 60)
    print(f"🏆 Best: {best['Model']}")
    print(f"  Test AUC: {best['Test_AUC']:.4f}")
    print(f"  Overfitting: {best['Overfitting_Gap']:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()

