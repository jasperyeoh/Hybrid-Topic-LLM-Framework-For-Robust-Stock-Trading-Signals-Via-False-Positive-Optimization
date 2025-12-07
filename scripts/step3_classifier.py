#!/usr/bin/env python3
"""
Step 3: Machine Learning Classification and Evaluation
Trains Random Forest and XGBoost classifiers with ablation study.

Prediction Task: Uses Day T news features to predict Day T+1 market movement.
This accounts for the delay between news publication and market reaction.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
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
ORIGINAL_DATA_PATH = os.path.join(DATA_DIR, "Combined_News_DJIA.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "classification_results.csv")
RESULTS_TABLE_PATH = os.path.join(DATA_DIR, "results_table.txt")

# Data split dates (as per proposal)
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
    """
    Advanced Feature Engineering: Extract continuous signals from noisy daily data.
    
    Priority 1: Sentiment Trend (Rolling Window)
    Priority 2: Topic-Sentiment Interaction
    Priority 3: Market Momentum
    """
    print("\n" + "=" * 60)
    print("🚀 Advanced Feature Engineering")
    print("=" * 60)
    
    # 1. Ensure sorted by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 2. [Priority 1] Sentiment Trend Features (Rolling Window)
    print("\n[Priority 1] Constructing Sentiment Trend Features...")
    df['Sentiment_MA3'] = df['Sentiment_Score'].rolling(window=3, min_periods=1).mean()
    df['Sentiment_MA7'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).mean()
    df['Sentiment_Vol'] = df['Sentiment_Score'].rolling(window=7, min_periods=1).std()
    print("  ✓ Added: Sentiment_MA3, Sentiment_MA7, Sentiment_Vol")
    
    # v2: Additional sentiment trend features if available
    if 'Expectation_Gap' in df.columns:
        df['Expectation_Gap_MA7'] = df['Expectation_Gap'].rolling(window=7, min_periods=1).mean()
        df['Relevance_Impact_Interaction'] = (df['Relevance_Score'] / 10.0) * (df['Impact_Score'] / 10.0)
        print("  ✓ Added v2 features: Expectation_Gap_MA7, Relevance_Impact_Interaction")
    
    # 3. [Priority 3] Market Momentum
    print("\n[Priority 3] Constructing Market Momentum Features...")
    df['Market_Lag1'] = df['Label']  # Day T label for predicting Day T+1
    print("  ✓ Added: Market_Lag1")
    
    # 4. [Priority 2] Topic-Sentiment Interaction Features
    print("\n[Priority 2] Constructing Topic-Sentiment Interaction Features...")
    interaction_cols = []
    for i in range(1, 11):
        col_name = f'Topic_{i}_Interaction'
        df[col_name] = df[f'Topic_{i}'] * df['Sentiment_Score']
        interaction_cols.append(col_name)
    print(f"  ✓ Added: {len(interaction_cols)} interaction features")
    
    # 5. Create Target: Day T+1 label
    df['Target_NextDay'] = df['Label'].shift(-1)
    
    print("\n" + "-" * 60)
    print("✅ Advanced Feature Engineering Complete")
    print("-" * 60)
    print(f"📊 New Feature Count: {3 + 1 + len(interaction_cols)} advanced features")
    print(f"   - Sentiment Trend: MA3, MA7, Vol (3 features)")
    print(f"   - Market Momentum: Lag1 (1 feature)")
    print(f"   - Topic-Sentiment Interaction: {len(interaction_cols)} features")
    print("-" * 60)
    
    return df, interaction_cols

def split_data(df, feature_cols):
    """
    Split data into training and test sets based on dates.
    Uses Day T features to predict Day T+1 labels.
    """
    print("\nSplitting data by date...")
    print("⚠️  Using Day T features to predict Day T+1 labels")
    
    # Clean data: Remove rows with NaN in features or target
    # Rolling(7) causes first 6 rows to have NaN, shift(-1) causes last row to have NaN
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    
    print(f"  Rows after cleaning: {len(df_clean)} (removed {len(df) - len(df_clean)} rows with NaN)")
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    print(f"Training set: {len(train_df)} rows ({TRAIN_START} to {TRAIN_END})")
    print(f"  Features: Day T, Labels: Day T+1")
    print(f"Test set: {len(test_df)} rows ({TEST_START} to {TEST_END})")
    print(f"  Features: Day T, Labels: Day T+1")
    
    return train_df, test_df

def prepare_baseline_features(train_df, test_df):
    """Prepare TF-IDF features for baseline model."""
    print("\n[Baseline] Preparing TF-IDF features...")
    
    # Get Daily_Digest text
    train_texts = train_df['Daily_Digest'].fillna('').astype(str)
    test_texts = test_df['Daily_Digest'].fillna('').astype(str)
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        lowercase=True
    )
    
    # Fit and transform
    train_tfidf = vectorizer.fit_transform(train_texts)
    test_tfidf = vectorizer.transform(test_texts)
    
    print(f"  TF-IDF shape: {train_tfidf.shape}")
    
    # Apply PCA to reduce dimensionality
    print("  Applying PCA (50 components)...")
    pca = PCA(n_components=50, random_state=42)
    train_features = pca.fit_transform(train_tfidf.toarray())
    test_features = pca.transform(test_tfidf.toarray())
    
    print(f"  Final feature shape: {train_features.shape}")
    
    return train_features, test_features

def prepare_topic_features(train_df, test_df):
    """Prepare Topic-only features (10 dimensions)."""
    print("\n[Topic-Only] Preparing Topic features...")
    
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    train_features = train_df[topic_cols].values
    test_features = test_df[topic_cols].values
    
    print(f"  Feature shape: {train_features.shape}")
    return train_features, test_features

def prepare_sentiment_features(train_df, test_df):
    """Prepare Sentiment-only features (v2: 4 dimensions - Sentiment, Relevance, Impact, Expectation_Gap)."""
    print("\n[Sentiment-Only] Preparing Sentiment features...")
    
    # Check if v2 features exist
    sentiment_cols = ['Sentiment_Score']
    if 'Relevance_Score' in train_df.columns:
        sentiment_cols.extend(['Relevance_Score', 'Impact_Score', 'Expectation_Gap'])
        print("  Using v2 multi-dimensional sentiment features (4 features)")
    else:
        print("  Using v1 sentiment features (1 feature)")
    
    train_features = train_df[sentiment_cols].values
    test_features = test_df[sentiment_cols].values
    
    print(f"  Feature shape: {train_features.shape}")
    return train_features, test_features

def prepare_hybrid_features(train_df, test_df):
    """Prepare Hybrid features (Topic + Sentiment)."""
    print("\n[Hybrid] Preparing Hybrid features (Topic + Sentiment)...")
    
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    
    # Check if v2 features exist
    sentiment_cols = ['Sentiment_Score']
    if 'Relevance_Score' in train_df.columns:
        sentiment_cols.extend(['Relevance_Score', 'Impact_Score', 'Expectation_Gap'])
        print("  Using v2 multi-dimensional sentiment features")
    else:
        print("  Using v1 sentiment features")
    
    train_features = np.hstack([
        train_df[topic_cols].values,
        train_df[sentiment_cols].values
    ])
    test_features = np.hstack([
        test_df[topic_cols].values,
        test_df[sentiment_cols].values
    ])
    
    print(f"  Feature shape: {train_features.shape} (10 Topics + {len(sentiment_cols)} Sentiment features)")
    return train_features, test_features

def prepare_advanced_features(train_df, test_df, interaction_cols):
    """
    Prepare Advanced features with:
    - Sentiment Trend (MA3, MA7, Vol)
    - Market Momentum (Lag1)
    - Topic-Sentiment Interactions
    - Original Topics
    - v2: Additional sentiment dimensions (Relevance, Impact, Expectation_Gap)
    """
    print("\n[Advanced] Preparing Advanced features (Trend + Interaction + Momentum)...")
    
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    
    # Base sentiment features
    sentiment_base = ['Sentiment_Score', 'Sentiment_MA3', 'Sentiment_MA7', 'Sentiment_Vol']
    
    # v2: Add multi-dimensional sentiment features if available
    v2_features = []
    if 'Relevance_Score' in train_df.columns:
        v2_features.extend(['Relevance_Score', 'Impact_Score', 'Expectation_Gap'])
        if 'Expectation_Gap_MA7' in train_df.columns:
            v2_features.append('Expectation_Gap_MA7')
        if 'Relevance_Impact_Interaction' in train_df.columns:
            v2_features.append('Relevance_Impact_Interaction')
        print("  ✓ Including v2 multi-dimensional sentiment features")
    
    # Combine all advanced features
    feature_cols = (
        sentiment_base +                                                          # Sentiment Trend
        v2_features +                                                             # v2 Sentiment features
        ['Market_Lag1'] +                                                         # Market Momentum
        interaction_cols +                                                        # Topic-Sentiment Interactions
        topic_cols                                                                # Original Topics
    )
    
    train_features = train_df[feature_cols].values
    test_features = test_df[feature_cols].values
    
    print(f"  Feature shape: {train_features.shape}")
    print(f"  Feature breakdown:")
    print(f"    - Sentiment Trend: {len(sentiment_base)} features (Score, MA3, MA7, Vol)")
    if v2_features:
        print(f"    - v2 Sentiment Features: {len(v2_features)} features")
    print(f"    - Market Momentum: 1 feature (Lag1)")
    print(f"    - Topic-Sentiment Interactions: {len(interaction_cols)} features")
    print(f"    - Original Topics: {len(topic_cols)} features")
    print(f"    - Total: {len(feature_cols)} features")
    
    return train_features, test_features, feature_cols

def train_and_evaluate(model_name, model, train_X, train_y, test_X, test_y):
    """Train model and evaluate performance."""
    print(f"\n  Training {model_name}...")
    model.fit(train_X, train_y)
    
    # Predictions
    train_pred = model.predict(train_X)
    test_pred = model.predict(test_X)
    test_proba = model.predict_proba(test_X)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(train_y, train_pred)
    test_acc = accuracy_score(test_y, test_pred)
    test_auc = roc_auc_score(test_y, test_proba)
    
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    
    return {
        'model_name': model_name,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'test_auc': test_auc,
        'predictions': test_pred,
        'probabilities': test_proba
    }

def run_ablation_study(train_df, test_df, interaction_cols=None):
    """Run ablation study with different feature sets."""
    print("\n" + "=" * 60)
    print("Running Ablation Study")
    print("=" * 60)
    print("Prediction Task: Day T features → Day T+1 labels")
    print("=" * 60)
    
    # Use T+1 labels for prediction
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    print(f"\nLabel distribution (Training):")
    print(f"  Label 0: {sum(train_y == 0)}, Label 1: {sum(train_y == 1)}")
    print(f"Label distribution (Test):")
    print(f"  Label 0: {sum(test_y == 0)}, Label 1: {sum(test_y == 1)}")
    
    results = []
    
    # 1. Baseline: TF-IDF + PCA
    print("\n[1/4] Baseline Model (TF-IDF + PCA)")
    train_X_baseline, test_X_baseline = prepare_baseline_features(train_df, test_df)
    
    # Random Forest Baseline
    rf_baseline = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    result_rf_baseline = train_and_evaluate(
        "Baseline (TF-IDF) - Random Forest",
        rf_baseline, train_X_baseline, train_y, test_X_baseline, test_y
    )
    results.append(result_rf_baseline)
    
    # XGBoost Baseline
    if XGBOOST_AVAILABLE:
        xgb_baseline = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        result_xgb_baseline = train_and_evaluate(
            "Baseline (TF-IDF) - XGBoost",
            xgb_baseline, train_X_baseline, train_y, test_X_baseline, test_y
        )
        results.append(result_xgb_baseline)
    
    # 2. Topic-Only
    print("\n[2/4] Topic-Only Model")
    train_X_topic, test_X_topic = prepare_topic_features(train_df, test_df)
    
    rf_topic = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    result_rf_topic = train_and_evaluate(
        "Topic-Only - Random Forest",
        rf_topic, train_X_topic, train_y, test_X_topic, test_y
    )
    results.append(result_rf_topic)
    
    if XGBOOST_AVAILABLE:
        xgb_topic = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        result_xgb_topic = train_and_evaluate(
            "Topic-Only - XGBoost",
            xgb_topic, train_X_topic, train_y, test_X_topic, test_y
        )
        results.append(result_xgb_topic)
    
    # 3. Sentiment-Only
    print("\n[3/4] Sentiment-Only Model")
    train_X_sentiment, test_X_sentiment = prepare_sentiment_features(train_df, test_df)
    
    rf_sentiment = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    result_rf_sentiment = train_and_evaluate(
        "Sentiment-Only (LLM) - Random Forest",
        rf_sentiment, train_X_sentiment, train_y, test_X_sentiment, test_y
    )
    results.append(result_rf_sentiment)
    
    if XGBOOST_AVAILABLE:
        xgb_sentiment = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        result_xgb_sentiment = train_and_evaluate(
            "Sentiment-Only (LLM) - XGBoost",
            xgb_sentiment, train_X_sentiment, train_y, test_X_sentiment, test_y
        )
        results.append(result_xgb_sentiment)
    
    # 4. Hybrid Model (Ours)
    print("\n[4/5] Hybrid Model (Topic + Sentiment) - Ours")
    train_X_hybrid, test_X_hybrid = prepare_hybrid_features(train_df, test_df)
    
    rf_hybrid = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    result_rf_hybrid = train_and_evaluate(
        "Hybrid Model (Ours) - Random Forest",
        rf_hybrid, train_X_hybrid, train_y, test_X_hybrid, test_y
    )
    results.append(result_rf_hybrid)
    
    if XGBOOST_AVAILABLE:
        xgb_hybrid = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        result_xgb_hybrid = train_and_evaluate(
            "Hybrid Model (Ours) - XGBoost",
            xgb_hybrid, train_X_hybrid, train_y, test_X_hybrid, test_y
        )
        results.append(result_xgb_hybrid)
    
    # 5. Advanced Model (Trend + Interaction + Momentum) - NEW!
    if interaction_cols is not None:
        print("\n[5/5] 🚀 Advanced Model (Trend + Interaction + Momentum) - NEW!")
        train_X_advanced, test_X_advanced, feature_cols = prepare_advanced_features(
            train_df, test_df, interaction_cols
        )
        
        rf_advanced = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        result_rf_advanced = train_and_evaluate(
            "Advanced Model (Trend+Interaction+Momentum) - Random Forest",
            rf_advanced, train_X_advanced, train_y, test_X_advanced, test_y
        )
        results.append(result_rf_advanced)
        
        # Extract feature importance for XGBoost
        if XGBOOST_AVAILABLE:
            xgb_advanced = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            result_xgb_advanced = train_and_evaluate(
                "Advanced Model (Trend+Interaction+Momentum) - XGBoost",
                xgb_advanced, train_X_advanced, train_y, test_X_advanced, test_y
            )
            results.append(result_xgb_advanced)
            
            # Print feature importance
            print(f"\n  📊 Top 15 Feature Importance (XGBoost Advanced Model):")
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': xgb_advanced.feature_importances_
            }).sort_values('importance', ascending=False)
            
            for idx, row in feature_importance.head(15).iterrows():
                print(f"    {row['feature']:35s} {row['importance']:.4f}")
    
    return results

def print_results_table(results):
    """Print formatted results table."""
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    
    # Create results DataFrame
    results_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'Train Accuracy': f"{r['train_accuracy']:.4f}",
            'Test Accuracy': f"{r['test_accuracy']:.4f}",
            'Test AUC': f"{r['test_auc']:.4f}"
        }
        for r in results
    ])
    
    print("\n" + results_df.to_string(index=False))
    
    # Save to file
    with open(RESULTS_TABLE_PATH, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Classification Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"\n✓ Results saved to: {RESULTS_TABLE_PATH}")
    
    return results_df

def main():
    print("=" * 60)
    print("Step 3: Machine Learning Classification and Evaluation")
    print("=" * 60)
    
    # Load data
    df = load_data()
    
    # Advanced Feature Engineering
    df, interaction_cols = advanced_feature_engineering(df)
    
    # Define feature columns for data cleaning
    topic_cols = [f'Topic_{i}' for i in range(1, 11)]
    feature_cols = (
        ['Sentiment_Score', 'Sentiment_MA3', 'Sentiment_MA7', 'Sentiment_Vol'] +
        ['Market_Lag1'] +
        interaction_cols +
        topic_cols
    )
    
    # Split data (with feature cleaning)
    train_df, test_df = split_data(df, feature_cols)
    
    # Run ablation study (including Advanced model)
    results = run_ablation_study(train_df, test_df, interaction_cols)
    
    # Print and save results
    results_df = print_results_table(results)
    
    # Find best model
    best_model = max(results, key=lambda x: x['test_auc'])
    print(f"\n{'=' * 60}")
    print(f"Best Model: {best_model['model_name']}")
    print(f"  Test Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"  Test AUC: {best_model['test_auc']:.4f}")
    print(f"{'=' * 60}")
    
    # Save detailed results
    detailed_results = []
    for r in results:
        detailed_results.append({
            'Model': r['model_name'],
            'Train_Accuracy': r['train_accuracy'],
            'Test_Accuracy': r['test_accuracy'],
            'Test_AUC': r['test_auc']
        })
    
    results_output = pd.DataFrame(detailed_results)
    results_output.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✓ Detailed results saved to: {OUTPUT_PATH}")
    
    print("\n" + "=" * 60)
    print("✓ All steps completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()

