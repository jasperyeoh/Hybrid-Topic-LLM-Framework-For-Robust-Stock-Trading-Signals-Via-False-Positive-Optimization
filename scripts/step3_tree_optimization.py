#!/usr/bin/env python3
"""
Step 3: Tree Models Optimization
专门优化树模型（Random Forest, ExtraTrees, XGBoost, LightGBM）
使用网格搜索和多种策略来提升树模型性能
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️  LightGBM not available. Install with: pip install lightgbm")

# File paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "classification_results_tree_optimized.csv")
RESULTS_TABLE_PATH = os.path.join(DATA_DIR, "results_table_tree_optimized.txt")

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
    """Focused feature engineering."""
    print("\n" + "=" * 60)
    print("🎯 Feature Engineering")
    print("=" * 60)
    
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Core features
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_MA14'] = df['Sentiment_Score'].rolling(window=14, min_periods=1).mean()
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    df['Sentiment_Change'] = df['Sentiment_Score'].diff()
    
    if 'Expectation_Gap' in df.columns:
        df['Expectation_Gap_MA7'] = df['Expectation_Gap'].rolling(window=7, min_periods=1).mean()
        df['Relevance_Impact_Interaction'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
    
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
    
    print("✅ Feature Engineering Complete")
    return df, interaction_cols, topic_trend_cols

def smart_feature_selection(train_X, train_y, feature_cols, k=25):
    """Smart feature selection."""
    print(f"\n[Feature Selection] Selecting top {k} features...")
    
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    
    # Hybrid method
    f_selector = SelectKBest(f_classif, k=k)
    mi_selector = SelectKBest(mutual_info_classif, k=k)
    
    f_selector.fit(train_X_scaled, train_y)
    mi_selector.fit(train_X_scaled, train_y)
    
    f_scores = f_selector.scores_
    mi_scores = mi_selector.scores_
    
    f_scores_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-10)
    mi_scores_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)
    
    combined_scores = (f_scores_norm + mi_scores_norm) / 2
    top_k_indices = np.argsort(combined_scores)[-k:]
    
    train_X_selected = train_X_scaled[:, top_k_indices]
    selected_features = [feature_cols[i] for i in top_k_indices]
    
    print(f"  Selected {len(selected_features)} features")
    return train_X_selected, selected_features, scaler, top_k_indices

def split_data(df, feature_cols):
    """Split data."""
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    print(f"\nData split: Train={len(train_df)}, Test={len(test_df)}")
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

def optimize_random_forest(train_X, train_y, test_X, test_y):
    """Optimize Random Forest with grid search."""
    print("\n" + "=" * 60)
    print("[1/6] Random Forest Optimization")
    print("=" * 60)
    
    results = []
    
    # Strategy 1: Very Conservative (shallow trees, high min_samples)
    print("\n[Strategy 1] Very Conservative RF...")
    rf_vc = RandomForestClassifier(
        n_estimators=300,
        max_depth=3,
        min_samples_split=50,
        min_samples_leaf=25,
        max_features='sqrt',
        max_samples=0.8,  # Bootstrap sampling
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("RF (Very Conservative)", rf_vc, train_X, train_y, test_X, test_y)
    results.append(result)
    print(f"  OOB Score: {rf_vc.oob_score_:.4f}")
    
    # Strategy 2: Balanced (moderate regularization)
    print("\n[Strategy 2] Balanced RF...")
    rf_balanced = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_split=30,
        min_samples_leaf=15,
        max_features='sqrt',
        max_samples=0.85,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("RF (Balanced)", rf_balanced, train_X, train_y, test_X, test_y)
    results.append(result)
    print(f"  OOB Score: {rf_balanced.oob_score_:.4f}")
    
    # Strategy 3: Grid Search (focused on best range)
    print("\n[Strategy 3] Grid Search RF...")
    tscv = TimeSeriesSplit(n_splits=3)
    
    param_grid = {
        'n_estimators': [150, 200, 250],
        'max_depth': [3, 4, 5],
        'min_samples_split': [20, 30, 40],
        'min_samples_leaf': [10, 15, 20],
        'max_features': ['sqrt', 'log2']
    }
    
    rf_base = RandomForestClassifier(
        max_samples=0.8,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    
    print("  Running grid search (this may take a while)...")
    grid_search = GridSearchCV(
        rf_base, param_grid, cv=tscv, scoring='roc_auc',
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(train_X, train_y)
    
    print(f"  Best Parameters: {grid_search.best_params_}")
    print(f"  Best CV Score: {grid_search.best_score_:.4f}")
    
    result = train_and_evaluate("RF (Grid Search)", grid_search.best_estimator_, 
                               train_X, train_y, test_X, test_y)
    results.append(result)
    print(f"  OOB Score: {grid_search.best_estimator_.oob_score_:.4f}")
    
    return results

def optimize_extra_trees(train_X, train_y, test_X, test_y):
    """Optimize Extra Trees."""
    print("\n" + "=" * 60)
    print("[2/6] Extra Trees Optimization")
    print("=" * 60)
    
    results = []
    
    # Extra Trees with more randomness
    print("\n[Strategy] Extra Trees (More Randomness)...")
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_split=30,
        min_samples_leaf=15,
        max_features='sqrt',
        max_samples=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("Extra Trees", et, train_X, train_y, test_X, test_y)
    results.append(result)
    print(f"  OOB Score: {et.oob_score_:.4f}")
    
    return results

def optimize_xgboost(train_X, train_y, test_X, test_y):
    """Optimize XGBoost."""
    if not XGBOOST_AVAILABLE:
        return []
    
    print("\n" + "=" * 60)
    print("[3/6] XGBoost Optimization")
    print("=" * 60)
    
    results = []
    
    # Strategy 1: Conservative (already proven best)
    print("\n[Strategy 1] Conservative XGBoost...")
    xgb_conservative = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=3.0,
        min_child_weight=5,
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("XGBoost (Conservative)", xgb_conservative, 
                               train_X, train_y, test_X, test_y)
    results.append(result)
    
    # Strategy 2: Slightly less conservative
    print("\n[Strategy 2] Balanced XGBoost...")
    xgb_balanced = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        min_child_weight=3,
        random_state=42,
        n_jobs=-1
    )
    result = train_and_evaluate("XGBoost (Balanced)", xgb_balanced, 
                               train_X, train_y, test_X, test_y)
    results.append(result)
    
    return results

def optimize_lightgbm(train_X, train_y, test_X, test_y):
    """Optimize LightGBM."""
    if not LIGHTGBM_AVAILABLE:
        return []
    
    print("\n" + "=" * 60)
    print("[4/6] LightGBM Optimization")
    print("=" * 60)
    
    results = []
    
    # Strategy 1: Conservative LightGBM
    print("\n[Strategy 1] Conservative LightGBM...")
    lgb_conservative = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=3.0,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    result = train_and_evaluate("LightGBM (Conservative)", lgb_conservative, 
                               train_X, train_y, test_X, test_y)
    results.append(result)
    
    # Strategy 2: Balanced LightGBM
    print("\n[Strategy 2] Balanced LightGBM...")
    lgb_balanced = lgb.LGBMClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        min_child_samples=15,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    result = train_and_evaluate("LightGBM (Balanced)", lgb_balanced, 
                               train_X, train_y, test_X, test_y)
    results.append(result)
    
    return results

def create_tree_ensemble(train_X, train_y, test_X, test_y):
    """Create ensemble of best tree models."""
    print("\n" + "=" * 60)
    print("[5/6] Tree Models Ensemble")
    print("=" * 60)
    
    results = []
    
    # Get best models from each category
    ensemble_models = []
    
    # Best RF
    rf_best = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_split=30,
        min_samples_leaf=15,
        max_features='sqrt',
        max_samples=0.85,
        random_state=42,
        n_jobs=-1
    )
    ensemble_models.append(('rf', rf_best))
    
    # Best XGBoost
    if XGBOOST_AVAILABLE:
        xgb_best = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=3.0,
            min_child_weight=5,
            random_state=42,
            n_jobs=-1
        )
        ensemble_models.append(('xgb', xgb_best))
    
    # Best LightGBM
    if LIGHTGBM_AVAILABLE:
        lgb_best = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=3.0,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        ensemble_models.append(('lgb', lgb_best))
    
    # Extra Trees
    et_best = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_split=30,
        min_samples_leaf=15,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    ensemble_models.append(('et', et_best))
    
    # Weighted voting (higher weight for better models)
    ensemble = VotingClassifier(
        estimators=ensemble_models,
        voting='soft',
        weights=[2, 3, 3, 2] if XGBOOST_AVAILABLE and LIGHTGBM_AVAILABLE else [2, 3, 2]
    )
    
    result = train_and_evaluate("Tree Ensemble", ensemble, train_X, train_y, test_X, test_y)
    results.append(result)
    
    return results

def main():
    print("=" * 60)
    print("Step 3: Tree Models Optimization")
    print("=" * 60)
    print("Focus: Random Forest, Extra Trees, XGBoost, LightGBM")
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
    
    # Feature selection
    train_X_selected, selected_features, scaler, selected_indices = smart_feature_selection(
        train_X, train_y, feature_cols, k=25
    )
    test_X_selected = scaler.transform(test_X)[:, selected_indices]
    
    results = []
    
    # Optimize each tree model
    results.extend(optimize_random_forest(train_X_selected, train_y, test_X_selected, test_y))
    results.extend(optimize_extra_trees(train_X_selected, train_y, test_X_selected, test_y))
    results.extend(optimize_xgboost(train_X_selected, train_y, test_X_selected, test_y))
    results.extend(optimize_lightgbm(train_X_selected, train_y, test_X_selected, test_y))
    results.extend(create_tree_ensemble(train_X_selected, train_y, test_X_selected, test_y))
    
    # Print summary
    print("\n" + "=" * 60)
    print("Tree Models Optimization Results")
    print("=" * 60)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Test_AUC', ascending=False)
    print("\n" + results_df.to_string(index=False))
    
    # Save
    results_df.to_csv(OUTPUT_PATH, index=False)
    with open(RESULTS_TABLE_PATH, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Tree Models Optimization Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write(f"\n\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    best = results_df.iloc[0]
    print("\n" + "=" * 60)
    print(f"🏆 Best Tree Model: {best['Model']}")
    print(f"  Test AUC: {best['Test_AUC']:.4f} ({best['Test_AUC']*100:.2f}%)")
    print(f"  Overfitting: {best['Overfitting_Gap']:.4f}")
    print("=" * 60)
    
    # Compare with previous best
    print("\n📊 Comparison with Previous Best:")
    print(f"  Previous Best (XGBoost Conservative): 0.6082 (60.82%)")
    print(f"  Current Best ({best['Model']}): {best['Test_AUC']:.4f} ({best['Test_AUC']*100:.2f}%)")
    improvement = best['Test_AUC'] - 0.6082
    if improvement > 0:
        print(f"  Improvement: +{improvement:.4f} (+{improvement/0.6082*100:.2f}%) ⭐")
    else:
        print(f"  Change: {improvement:.4f} ({improvement/0.6082*100:.2f}%)")

if __name__ == "__main__":
    main()

