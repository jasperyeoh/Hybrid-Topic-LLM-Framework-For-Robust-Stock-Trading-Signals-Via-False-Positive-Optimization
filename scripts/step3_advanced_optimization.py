#!/usr/bin/env python3
"""
Step 3: Advanced Optimization Strategies
Implements multiple optimization techniques to improve model performance:
1. Hyperparameter tuning with GridSearchCV
2. Advanced feature engineering
3. Stacking ensemble
4. Class imbalance handling
5. Time-series cross-validation
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Will skip XGBoost models.")

# File paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "classification_results_advanced.csv")
RESULTS_TABLE_PATH = os.path.join(DATA_DIR, "results_table_advanced.txt")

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
    """Advanced Feature Engineering with additional optimizations."""
    print("\n" + "=" * 60)
    print("🚀 Advanced Feature Engineering (Enhanced)")
    print("=" * 60)
    
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. Sentiment Trend Features (Enhanced)
    print("\n[1] Enhanced Sentiment Trend Features...")
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_MA14'] = df['Sentiment_Score'].rolling(window=14, min_periods=1).mean()
    df['Sentiment_MA30'] = df['Sentiment_Score'].rolling(window=30, min_periods=1).mean()  # NEW
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    df['Sentiment_Change'] = df['Sentiment_Score'].diff()
    df['Sentiment_Momentum'] = df['Sentiment_Score'] - df['Sentiment_Score'].shift(3)  # NEW: 3-day momentum
    
    # v2 Sentiment Features
    if 'Expectation_Gap' in df.columns:
        df['Expectation_Gap_MA7'] = df['Expectation_Gap'].rolling(window=7, min_periods=1).mean()
        df['Relevance_Impact_Interaction'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
        df['Sentiment_Expectation_Interaction'] = df['Sentiment_Score'] * df['Expectation_Gap']  # NEW
        print("  ✓ Added v2 features: Expectation_Gap_MA7, Relevance_Impact_Interaction, Sentiment_Expectation_Interaction")
    
    # 2. Market Momentum (Enhanced)
    print("\n[2] Enhanced Market Momentum Features...")
    df['Market_Lag1'] = df['Label']
    df['Market_Lag2'] = df['Label'].shift(1)
    df['Market_Lag3'] = df['Label'].shift(2)  # NEW
    df['Market_MA3'] = df['Label'].rolling(window=3, min_periods=1).mean()  # NEW
    df['Market_MA7'] = df['Label'].rolling(window=7, min_periods=1).mean()  # NEW
    
    # 3. Topic-Sentiment Interactions (Enhanced)
    print("\n[3] Enhanced Topic-Sentiment Interaction Features...")
    interaction_cols = []
    for i in range(1, 11):
        # Original interaction
        col_name = f'Topic_{i}_Interaction'
        df[col_name] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(col_name)
        
        # NEW: Weighted interaction with relevance
        if 'Relevance_Score' in df.columns:
            col_name_weighted = f'Topic_{i}_Weighted'
            df[col_name_weighted] = df[f'Topic_{i}'] * df['Sentiment_Score'] * (df['Relevance_Score'] / 10.0)
            interaction_cols.append(col_name_weighted)
    
    # 4. Topic Trend Features (Enhanced)
    print("\n[4] Enhanced Topic Trend Features...")
    topic_trend_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_MA7'
        df[col_name] = df[f'Topic_{i}'].rolling(window=7, min_periods=1).mean()
        topic_trend_cols.append(col_name)
        
        # NEW: Topic volatility
        col_name_vol = f'Topic_{i}_Vol'
        df[col_name_vol] = df[f'Topic_{i}'].rolling(window=7, min_periods=1).std()
        topic_trend_cols.append(col_name_vol)
    
    # 5. NEW: Cross-feature interactions
    print("\n[5] Cross-Feature Interactions...")
    if 'Relevance_Score' in df.columns and 'Impact_Score' in df.columns:
        df['Relevance_Impact_Product'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
        df['Sentiment_Relevance_Product'] = df['Sentiment_Score'] * (df['Relevance_Score'] / 10.0)
        df['Impact_Expectation_Product'] = (df['Impact_Score'] / 10.0) * df['Expectation_Gap']
    
    # 6. NEW: Time-based features
    print("\n[6] Time-Based Features...")
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Quarter'] = df['Date'].dt.quarter
    # One-hot encode day of week (market behavior differs by day)
    for day in range(5):  # Monday to Friday
        df[f'DayOfWeek_{day}'] = (df['DayOfWeek'] == day).astype(int)
    
    # Create Target
    df['Target_NextDay'] = df['Label'].shift(-1)
    
    print("\n" + "-" * 60)
    print("✅ Enhanced Feature Engineering Complete")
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
    
    # Check class imbalance
    train_pos = (train_df['Target_NextDay'] == 1).sum()
    train_neg = (train_df['Target_NextDay'] == 0).sum()
    test_pos = (test_df['Target_NextDay'] == 1).sum()
    test_neg = (test_df['Target_NextDay'] == 0).sum()
    
    print(f"\nLabel distribution:")
    print(f"  Training: {train_neg} (0) vs {train_pos} (1) - {train_pos/(train_pos+train_neg)*100:.1f}% positive")
    print(f"  Test: {test_neg} (0) vs {test_pos} (1) - {test_pos/(test_pos+test_neg)*100:.1f}% positive")
    
    return train_df, test_df

def prepare_features(train_df, test_df):
    """Prepare features with scaling and selection."""
    print("\n[Advanced] Preparing features...")
    
    # Get all feature columns (exclude Date, Label, Target_NextDay, Daily_Digest, Reasoning)
    exclude_cols = ['Date', 'Label', 'Target_NextDay', 'Daily_Digest', 'Sentiment_Reasoning']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    print(f"  Total features available: {len(feature_cols)}")
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    # Feature scaling
    print("  Applying feature scaling...")
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    # Feature selection: Use RFE (Recursive Feature Elimination) for better selection
    print("  Applying RFE feature selection (top 30 features)...")
    from sklearn.linear_model import LogisticRegression
    base_estimator = LogisticRegression(max_iter=1000, random_state=42)
    selector = RFE(base_estimator, n_features_to_select=min(30, len(feature_cols)), step=1)
    train_X_selected = selector.fit_transform(train_X_scaled, train_y)
    test_X_selected = selector.transform(test_X_scaled)
    
    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
    print(f"  Selected {len(selected_features)} features")
    print(f"  Top 10 selected features:")
    for feat in selected_features[:10]:
        print(f"    - {feat}")
    
    return train_X_selected, test_X_selected, train_y, test_y, selected_features

def hyperparameter_tuning_xgboost(train_X, train_y):
    """Hyperparameter tuning for XGBoost using GridSearchCV."""
    if not XGBOOST_AVAILABLE:
        return None
    
    print("\n[Hyperparameter Tuning] XGBoost...")
    print("  Running grid search (this may take a while)...")
    
    # Use TimeSeriesSplit for cross-validation
    tscv = TimeSeriesSplit(n_splits=3)
    
    param_grid = {
        'max_depth': [3, 4, 5],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [100, 150],
        'subsample': [0.8, 0.9],
        'colsample_bytree': [0.8, 0.9],
        'reg_alpha': [0.1, 0.5],
        'reg_lambda': [1.0, 2.0]
    }
    
    xgb_base = xgb.XGBClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        xgb_base, param_grid, cv=tscv, scoring='roc_auc',
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(train_X, train_y)
    
    print(f"  Best Parameters: {grid_search.best_params_}")
    print(f"  Best CV Score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

def train_and_evaluate(model_name, model, train_X, train_y, test_X, test_y):
    """Train and evaluate with detailed metrics."""
    print(f"\n  Training {model_name}...")
    model.fit(train_X, train_y)
    
    train_pred = model.predict(train_X)
    test_pred = model.predict(test_X)
    test_proba = model.predict_proba(test_X)[:, 1]
    
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    overfitting_gap = train_acc - test_acc
    
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    print(f"  Overfitting Gap: {overfitting_gap:.4f} {'⚠️' if overfitting_gap > 0.1 else '✓'}")
    
    return {
        'Model': model_name,
        'Train_Accuracy': train_acc,
        'Test_Accuracy': test_acc,
        'Test_AUC': test_auc,
        'Overfitting_Gap': overfitting_gap
    }

def main():
    print("=" * 60)
    print("Step 3: Advanced Optimization Strategies")
    print("=" * 60)
    print("Focus: Hyperparameter tuning, advanced features, stacking")
    print("=" * 60)
    
    # Load and prepare data
    df = load_data()
    df, interaction_cols, topic_trend_cols = advanced_feature_engineering(df)
    
    # Get feature columns
    exclude_cols = ['Date', 'Label', 'Target_NextDay', 'Daily_Digest', 'Sentiment_Reasoning']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    train_df, test_df = split_data(df, feature_cols)
    train_X, test_X, train_y, test_y, selected_features = prepare_features(train_df, test_df)
    
    results = []
    
    # 1. Hyperparameter-tuned XGBoost
    if XGBOOST_AVAILABLE:
        print("\n" + "=" * 60)
        print("[1/4] Hyperparameter-Tuned XGBoost")
        print("=" * 60)
        
        xgb_tuned = hyperparameter_tuning_xgboost(train_X, train_y)
        if xgb_tuned:
            result_xgb = train_and_evaluate(
                "XGBoost (Tuned)",
                xgb_tuned, train_X, train_y, test_X, test_y
            )
            results.append(result_xgb)
            
            # Feature importance
            print(f"\n  📊 Top 10 Feature Importance:")
            feature_importance = pd.DataFrame({
                'feature': selected_features,
                'importance': xgb_tuned.feature_importances_
            }).sort_values('importance', ascending=False)
            
            for idx, row in feature_importance.head(10).iterrows():
                print(f"    {row['feature']:35s} {row['importance']:.4f}")
    
    # 2. Calibrated Classifier (improves probability estimates)
    print("\n" + "=" * 60)
    print("[2/4] Calibrated XGBoost")
    print("=" * 60)
    
    if XGBOOST_AVAILABLE:
        xgb_base = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1
        )
        xgb_calibrated = CalibratedClassifierCV(xgb_base, method='isotonic', cv=3)
        result_cal = train_and_evaluate(
            "XGBoost (Calibrated)",
            xgb_calibrated, train_X, train_y, test_X, test_y
        )
        results.append(result_cal)
    
    # 3. Stacking Ensemble
    print("\n" + "=" * 60)
    print("[3/4] Stacking Ensemble")
    print("=" * 60)
    
    base_models = [
        ('lr', LogisticRegression(C=0.1, penalty='l2', max_iter=1000, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=20, random_state=42, n_jobs=-1))
    ]
    
    if XGBOOST_AVAILABLE:
        base_models.append(('xgb', xgb.XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            random_state=42, n_jobs=-1
        )))
    
    stacking = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        cv=3,
        n_jobs=-1
    )
    
    result_stacking = train_and_evaluate(
        "Stacking Ensemble",
        stacking, train_X, train_y, test_X, test_y
    )
    results.append(result_stacking)
    
    # 4. Weighted Voting Ensemble (best models)
    print("\n" + "=" * 60)
    print("[4/4] Weighted Voting Ensemble")
    print("=" * 60)
    
    if XGBOOST_AVAILABLE:
        ensemble_models = [
            ('xgb_tuned', xgb_tuned if 'xgb_tuned' in locals() else xgb.XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05,
                random_state=42, n_jobs=-1
            )),
            ('xgb_cal', xgb_calibrated if 'xgb_calibrated' in locals() else xgb_base),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)),
            ('lr', LogisticRegression(C=0.1, max_iter=1000, random_state=42))
        ]
        
        # Use soft voting with weights based on individual performance
        weighted_ensemble = VotingClassifier(
            estimators=ensemble_models,
            voting='soft',
            weights=[3, 3, 2, 1]  # Higher weight for better models
        )
        
        result_weighted = train_and_evaluate(
            "Weighted Voting Ensemble",
            weighted_ensemble, train_X, train_y, test_X, test_y
        )
        results.append(result_weighted)
    
    # Print results
    print("\n" + "=" * 60)
    print("Advanced Optimization Results Summary")
    print("=" * 60)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Test_AUC', ascending=False)
    
    print("\n" + results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✓ Results saved to: {OUTPUT_PATH}")
    
    # Save formatted table
    with open(RESULTS_TABLE_PATH, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Advanced Optimization Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write(f"\n\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"✓ Results table saved to: {RESULTS_TABLE_PATH}")
    
    # Find best model
    best_model = results_df.iloc[0]
    print("\n" + "=" * 60)
    print(f"🏆 Best Model: {best_model['Model']}")
    print(f"  Test Accuracy: {best_model['Test_Accuracy']:.4f}")
    print(f"  Test AUC: {best_model['Test_AUC']:.4f}")
    print(f"  Overfitting Gap: {best_model['Overfitting_Gap']:.4f}")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("✓ Advanced optimization complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

