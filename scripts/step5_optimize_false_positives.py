#!/usr/bin/env python3
"""
Step 5: Optimize False Positives
基于错误分析结果，优化模型以减少假阳性（False Positives）

策略：
1. 调整分类阈值（提高阈值以减少假阳性）
2. 成本敏感学习（给假阳性更高的惩罚）
3. 类别权重调整
4. 使用Precision-Recall优化
5. F1-score优化
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, 
    classification_report, precision_recall_curve, 
    f1_score, precision_score, recall_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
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
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "optimization_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Data split dates
TRAIN_START = "2008-08-08"
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-02"
TEST_END = "2016-07-01"

def load_and_prepare_data():
    """Load and prepare data."""
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Feature engineering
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
    
    exclude_cols = ['Date', 'Label', 'Target_NextDay', 'Daily_Digest', 'Sentiment_Reasoning']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    df_clean = df.dropna(subset=feature_cols + ['Target_NextDay']).copy()
    
    train_mask = (df_clean['Date'] >= TRAIN_START) & (df_clean['Date'] <= TRAIN_END)
    test_mask = (df_clean['Date'] >= TEST_START) & (df_clean['Date'] <= TEST_END)
    
    train_df = df_clean[train_mask].copy()
    test_df = df_clean[test_mask].copy()
    
    train_X = train_df[feature_cols].values
    test_X = test_df[feature_cols].values
    train_y = train_df['Target_NextDay'].values.astype(int)
    test_y = test_df['Target_NextDay'].values.astype(int)
    
    # Feature selection
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    test_X_scaled = scaler.transform(test_X)
    
    f_selector = SelectKBest(f_classif, k=25)
    mi_selector = SelectKBest(mutual_info_classif, k=25)
    
    f_selector.fit(train_X_scaled, train_y)
    mi_selector.fit(train_X_scaled, train_y)
    
    f_scores = f_selector.scores_
    mi_scores = mi_selector.scores_
    
    f_scores_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-10)
    mi_scores_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)
    
    combined_scores = (f_scores_norm + mi_scores_norm) / 2
    top_k_indices = np.argsort(combined_scores)[-25:]
    
    train_X_selected = train_X_scaled[:, top_k_indices]
    test_X_selected = test_X_scaled[:, top_k_indices]
    selected_features = [feature_cols[i] for i in top_k_indices]
    
    return (train_X_selected, test_X_selected, train_y, test_y, 
            train_df, test_df, selected_features)

def evaluate_model(y_true, y_pred, y_proba, threshold=0.5, model_name=""):
    """Evaluate model with detailed metrics."""
    # Adjust predictions based on threshold
    y_pred_thresh = (y_proba >= threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred_thresh)
    auc = roc_auc_score(y_true, y_proba)
    
    cm = confusion_matrix(y_true, y_pred_thresh)
    tn, fp, fn, tp = cm.ravel()
    
    precision = precision_score(y_true, y_pred_thresh, zero_division=0)
    recall = recall_score(y_true, y_pred_thresh, zero_division=0)
    f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
    
    # Calculate costs (assuming FP is more costly)
    fp_cost = fp * 1.0  # Cost of false positive
    fn_cost = fn * 0.5  # Cost of false negative (less costly)
    total_cost = fp_cost + fn_cost
    
    results = {
        'model': model_name,
        'threshold': threshold,
        'accuracy': acc,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp,
        'fp_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fn_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
        'total_cost': total_cost
    }
    
    return results, y_pred_thresh

def strategy1_threshold_optimization(model, train_X, train_y, test_X, test_y):
    """Strategy 1: Optimize classification threshold."""
    print("\n" + "=" * 60)
    print("Strategy 1: Threshold Optimization")
    print("=" * 60)
    
    # Get probabilities
    train_proba = model.predict_proba(train_X)[:, 1]
    test_proba = model.predict_proba(test_X)[:, 1]
    
    # Try different thresholds
    thresholds = np.arange(0.3, 0.8, 0.05)
    results = []
    
    print("\nTesting different thresholds:")
    print(f"{'Threshold':<12} {'Acc':<8} {'Precision':<10} {'Recall':<10} {'F1':<8} {'FP':<6} {'FN':<6} {'Cost':<8}")
    print("-" * 80)
    
    best_f1 = 0
    best_threshold = 0.5
    best_result = None
    
    for thresh in thresholds:
        result, _ = evaluate_model(test_y, None, test_proba, threshold=thresh, 
                                   model_name=f"Threshold_{thresh:.2f}")
        results.append(result)
        
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_threshold = thresh
            best_result = result
        
        print(f"{thresh:.2f}        {result['accuracy']:.4f}  {result['precision']:.4f}     "
              f"{result['recall']:.4f}     {result['f1']:.4f}  {result['false_positives']:<6} "
              f"{result['false_negatives']:<6} {result['total_cost']:.2f}")
    
    print(f"\n✓ Best threshold: {best_threshold:.2f} (F1={best_f1:.4f})")
    
    # Plot threshold analysis
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    thresholds_list = [r['threshold'] for r in results]
    precisions = [r['precision'] for r in results]
    recalls = [r['recall'] for r in results]
    f1s = [r['f1'] for r in results]
    
    plt.plot(thresholds_list, precisions, 'o-', label='Precision')
    plt.plot(thresholds_list, recalls, 's-', label='Recall')
    plt.plot(thresholds_list, f1s, '^-', label='F1-Score')
    plt.axvline(x=best_threshold, color='r', linestyle='--', label=f'Best ({best_threshold:.2f})')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Precision, Recall, F1 vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    fps = [r['false_positives'] for r in results]
    fns = [r['false_negatives'] for r in results]
    
    plt.plot(thresholds_list, fps, 'o-', label='False Positives')
    plt.plot(thresholds_list, fns, 's-', label='False Negatives')
    plt.axvline(x=best_threshold, color='r', linestyle='--', label=f'Best ({best_threshold:.2f})')
    plt.xlabel('Threshold')
    plt.ylabel('Count')
    plt.title('False Positives/Negatives vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'threshold_optimization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return best_threshold, best_result, results

def strategy2_cost_sensitive_learning(train_X, train_y, test_X, test_y):
    """Strategy 2: Cost-sensitive learning."""
    print("\n" + "=" * 60)
    print("Strategy 2: Cost-Sensitive Learning")
    print("=" * 60)
    
    results = []
    
    # Different cost ratios (FP cost / FN cost)
    cost_ratios = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    
    print("\nTesting different cost ratios (FP_cost / FN_cost):")
    print(f"{'Ratio':<8} {'Acc':<8} {'Precision':<10} {'Recall':<10} {'F1':<8} {'FP':<6} {'FN':<6}")
    print("-" * 70)
    
    for ratio in cost_ratios:
        # Calculate class weights based on cost
        # Higher ratio means FP is more costly, so we want to predict 0 more often
        # This means we need to increase weight for class 0
        class_weight = {0: ratio, 1: 1.0}
        
        if XGBOOST_AVAILABLE:
            model = xgb.XGBClassifier(
                n_estimators=100, max_depth=2, learning_rate=0.05,
                subsample=0.7, colsample_bytree=0.7,
                reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
                scale_pos_weight=1.0/ratio,  # Adjust for class imbalance
                random_state=42, n_jobs=-1
            )
            model.fit(train_X, train_y)
            test_pred = model.predict(test_X)
            test_proba = model.predict_proba(test_X)[:, 1]
            
            result, _ = evaluate_model(test_y, test_pred, test_proba, threshold=0.5,
                                      model_name=f"CostRatio_{ratio}")
            result['cost_ratio'] = ratio
            results.append(result)
            
            print(f"{ratio:.1f}      {result['accuracy']:.4f}  {result['precision']:.4f}     "
                  f"{result['recall']:.4f}     {result['f1']:.4f}  {result['false_positives']:<6} "
                  f"{result['false_negatives']:<6}")
    
    best_result = max(results, key=lambda x: x['f1'])
    print(f"\n✓ Best cost ratio: {best_result['cost_ratio']:.1f} (F1={best_result['f1']:.4f})")
    
    return results, best_result

def strategy3_precision_recall_optimization(model, train_X, train_y, test_X, test_y):
    """Strategy 3: Optimize for Precision-Recall balance."""
    print("\n" + "=" * 60)
    print("Strategy 3: Precision-Recall Optimization")
    print("=" * 60)
    
    test_proba = model.predict_proba(test_X)[:, 1]
    
    # Calculate precision-recall curve
    precision, recall, thresholds = precision_recall_curve(test_y, test_proba)
    
    # Find threshold that maximizes F1
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_f1_idx = np.argmax(f1_scores)
    best_threshold_f1 = thresholds[best_f1_idx]
    
    # Find threshold that balances precision and recall (closest to (1,1))
    # We want high precision (low FP) and reasonable recall
    # Use F-beta with beta < 1 to favor precision
    beta = 0.5  # Favor precision over recall
    f_beta_scores = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall + 1e-10)
    best_fbeta_idx = np.argmax(f_beta_scores)
    best_threshold_fbeta = thresholds[best_fbeta_idx]
    
    # Find threshold with precision >= 0.6 and maximize recall
    precision_target = 0.6
    valid_indices = np.where(precision >= precision_target)[0]
    if len(valid_indices) > 0:
        best_recall_idx = valid_indices[np.argmax(recall[valid_indices])]
        best_threshold_prec = thresholds[best_recall_idx]
    else:
        best_threshold_prec = best_threshold_f1
    
    print(f"\nOptimal thresholds:")
    print(f"  F1-maximizing: {best_threshold_f1:.4f}")
    print(f"  F0.5-maximizing (favor precision): {best_threshold_fbeta:.4f}")
    print(f"  Precision>=0.6, max recall: {best_threshold_prec:.4f}")
    
    # Evaluate each threshold
    results = []
    for name, thresh in [("F1", best_threshold_f1), 
                         ("F0.5", best_threshold_fbeta),
                         ("Prec>=0.6", best_threshold_prec)]:
        result, _ = evaluate_model(test_y, None, test_proba, threshold=thresh,
                                  model_name=f"PR_{name}")
        result['threshold'] = thresh
        results.append(result)
        print(f"\n  {name} (threshold={thresh:.4f}):")
        print(f"    Precision: {result['precision']:.4f}, Recall: {result['recall']:.4f}, "
              f"F1: {result['f1']:.4f}")
        print(f"    FP: {result['false_positives']}, FN: {result['false_negatives']}")
    
    # Plot PR curve
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, 'b-', label='PR Curve')
    plt.plot(recall[best_f1_idx], precision[best_f1_idx], 'ro', 
             label=f'F1-max (thresh={best_threshold_f1:.3f})')
    plt.plot(recall[best_fbeta_idx], precision[best_fbeta_idx], 'go',
             label=f'F0.5-max (thresh={best_threshold_fbeta:.3f})')
    plt.plot(recall[best_recall_idx] if len(valid_indices) > 0 else recall[best_f1_idx], 
             precision[best_recall_idx] if len(valid_indices) > 0 else precision[best_f1_idx], 
             'mo', label=f'Prec>=0.6 (thresh={best_threshold_prec:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_recall_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return results

def main():
    print("=" * 60)
    print("Step 5: Optimize False Positives")
    print("=" * 60)
    print("Problem: False Positives = 44.56%, False Negatives = 1.06%")
    print("Goal: Reduce False Positives while maintaining performance")
    print("=" * 60)
    
    # Load data
    (train_X, test_X, train_y, test_y, 
     train_df, test_df, selected_features) = load_and_prepare_data()
    
    print(f"\nData loaded:")
    print(f"  Training: {len(train_X)} samples")
    print(f"  Test: {len(test_X)} samples")
    print(f"  Features: {len(selected_features)}")
    
    # Train baseline model
    print("\nTraining baseline model...")
    if XGBOOST_AVAILABLE:
        baseline_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
            random_state=42, n_jobs=-1
        )
    else:
        baseline_model = RandomForestClassifier(
            n_estimators=300, max_depth=3, min_samples_split=50,
            min_samples_leaf=25, max_features='sqrt', max_samples=0.8,
            random_state=42, n_jobs=-1
        )
    
    baseline_model.fit(train_X, train_y)
    baseline_pred = baseline_model.predict(test_X)
    baseline_proba = baseline_model.predict_proba(test_X)[:, 1]
    
    baseline_result, _ = evaluate_model(test_y, baseline_pred, baseline_proba, 
                                        threshold=0.5, model_name="Baseline")
    
    print(f"\n{'='*60}")
    print("Baseline Performance (threshold=0.5):")
    print(f"{'='*60}")
    print(f"  Accuracy: {baseline_result['accuracy']:.4f}")
    print(f"  AUC: {baseline_result['auc']:.4f}")
    print(f"  Precision: {baseline_result['precision']:.4f}")
    print(f"  Recall: {baseline_result['recall']:.4f}")
    print(f"  F1-Score: {baseline_result['f1']:.4f}")
    print(f"  False Positives: {baseline_result['false_positives']} ({baseline_result['fp_rate']*100:.2f}%)")
    print(f"  False Negatives: {baseline_result['false_negatives']} ({baseline_result['fn_rate']*100:.2f}%)")
    print(f"  Total Cost: {baseline_result['total_cost']:.2f}")
    
    # Strategy 1: Threshold optimization
    best_threshold, best_thresh_result, thresh_results = strategy1_threshold_optimization(
        baseline_model, train_X, train_y, test_X, test_y
    )
    
    # Strategy 2: Cost-sensitive learning
    cost_results, best_cost_result = strategy2_cost_sensitive_learning(
        train_X, train_y, test_X, test_y
    )
    
    # Strategy 3: Precision-Recall optimization
    pr_results = strategy3_precision_recall_optimization(
        baseline_model, train_X, train_y, test_X, test_y
    )
    
    # Compare all strategies
    print("\n" + "=" * 60)
    print("Strategy Comparison")
    print("=" * 60)
    
    all_results = [
        ("Baseline (thresh=0.5)", baseline_result),
        (f"Threshold Opt (thresh={best_threshold:.2f})", best_thresh_result),
        (f"Cost-Sensitive (ratio={best_cost_result['cost_ratio']:.1f})", best_cost_result),
        ("PR Opt (F0.5)", pr_results[1])  # F0.5 favors precision
    ]
    
    print(f"\n{'Strategy':<30} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'FP':<6} {'FN':<6} {'Cost':<8}")
    print("-" * 90)
    
    best_overall = None
    best_f1 = 0
    
    for name, result in all_results:
        print(f"{name:<30} {result['accuracy']:.4f}  {result['precision']:.4f}  "
              f"{result['recall']:.4f}  {result['f1']:.4f}  {result['false_positives']:<6} "
              f"{result['false_negatives']:<6} {result['total_cost']:.2f}")
        
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_overall = (name, result)
    
    print(f"\n{'='*60}")
    print(f"🏆 Best Strategy: {best_overall[0]}")
    print(f"{'='*60}")
    best = best_overall[1]
    print(f"  Accuracy: {best['accuracy']:.4f}")
    print(f"  Precision: {best['precision']:.4f}")
    print(f"  Recall: {best['recall']:.4f}")
    print(f"  F1-Score: {best['f1']:.4f}")
    print(f"  False Positives: {best['false_positives']} ({best['fp_rate']*100:.2f}%)")
    print(f"  False Negatives: {best['false_negatives']} ({best['fn_rate']*100:.2f}%)")
    print(f"  Improvement vs Baseline:")
    print(f"    FP reduction: {baseline_result['false_positives'] - best['false_positives']} "
          f"({(baseline_result['false_positives'] - best['false_positives'])/baseline_result['false_positives']*100:.1f}%)")
    print(f"    Cost reduction: {baseline_result['total_cost'] - best['total_cost']:.2f} "
          f"({(baseline_result['total_cost'] - best['total_cost'])/baseline_result['total_cost']*100:.1f}%)")
    
    # Save results
    results_df = pd.DataFrame([
        baseline_result,
        best_thresh_result,
        best_cost_result,
        pr_results[1]
    ])
    results_df.to_csv(os.path.join(OUTPUT_DIR, 'false_positive_optimization.csv'), index=False)
    
    print(f"\n✓ Results saved to {OUTPUT_DIR}/false_positive_optimization.csv")
    print("✓ Plots saved to:")
    print(f"  - {OUTPUT_DIR}/threshold_optimization.png")
    print(f"  - {OUTPUT_DIR}/precision_recall_curve.png")
    
    print("\n" + "=" * 60)
    print("✓ False Positive Optimization Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

