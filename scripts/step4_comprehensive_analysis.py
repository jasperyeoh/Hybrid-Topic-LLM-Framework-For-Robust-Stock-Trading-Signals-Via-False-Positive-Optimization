#!/usr/bin/env python3
"""
Step 4: Comprehensive Analysis
完成导师建议的所有改进项：
1. 统计显著性检验
2. TimeSeriesSplit CV评估
3. 错误分析
4. 特征重要性分析（SHAP）
5. 时间分析
6. Ablation Study
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import TimeSeriesSplit
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not available. Install with: pip install shap")

# File paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "analysis_results")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Data split dates
TRAIN_START = "2008-08-08"
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-02"
TEST_END = "2016-07-01"

def load_and_prepare_data():
    """Load and prepare data with features."""
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Feature engineering (same as focused optimization)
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
    
    # Hybrid feature selection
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
            train_df, test_df, selected_features, scaler, top_k_indices)

def statistical_significance_test(y_true, y_pred_baseline, y_pred_optimized, y_proba_baseline, y_proba_optimized):
    """Perform statistical significance tests."""
    print("\n" + "=" * 60)
    print("1. Statistical Significance Tests")
    print("=" * 60)
    
    results = {}
    
    # 1. Accuracy comparison (McNemar's test)
    try:
        from scipy.stats import mcnemar
        mcnemar_available = True
    except ImportError:
        # Use manual calculation if mcnemar not available
        mcnemar_available = False
    
    # Create contingency table
    both_correct = np.sum((y_pred_baseline == y_true) & (y_pred_optimized == y_true))
    baseline_correct = np.sum((y_pred_baseline == y_true) & (y_pred_optimized != y_true))
    optimized_correct = np.sum((y_pred_baseline != y_true) & (y_pred_optimized == y_true))
    both_wrong = np.sum((y_pred_baseline != y_true) & (y_pred_optimized != y_true))
    
    contingency_table = np.array([
        [both_correct, baseline_correct],
        [optimized_correct, both_wrong]
    ])
    
    if mcnemar_available:
        mcnemar_stat, mcnemar_p = mcnemar(contingency_table, exact=False, correction=True)
    else:
        # Manual McNemar test (chi-square approximation)
        b = baseline_correct
        c = optimized_correct
        if b + c > 0:
            mcnemar_stat = (abs(b - c) - 1)**2 / (b + c)  # with continuity correction
            from scipy.stats import chi2
            mcnemar_p = 1 - chi2.cdf(mcnemar_stat, df=1)
        else:
            mcnemar_stat, mcnemar_p = 0, 1.0
    results['mcnemar'] = {'statistic': mcnemar_stat, 'p_value': mcnemar_p}
    
    print(f"\nMcNemar's Test (Accuracy Comparison):")
    print(f"  Statistic: {mcnemar_stat:.4f}")
    print(f"  p-value: {mcnemar_p:.4f}")
    print(f"  Significant: {'Yes' if mcnemar_p < 0.05 else 'No'} ({'***' if mcnemar_p < 0.001 else '**' if mcnemar_p < 0.01 else '*' if mcnemar_p < 0.05 else 'ns'})")
    
    # 2. AUC comparison (Bootstrap test)
    n_bootstrap = 1000
    n_samples = len(y_true)
    baseline_aucs = []
    optimized_aucs = []
    
    np.random.seed(42)
    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, n_samples, replace=True)
        baseline_auc = roc_auc_score(y_true[indices], y_proba_baseline[indices])
        optimized_auc = roc_auc_score(y_true[indices], y_proba_optimized[indices])
        baseline_aucs.append(baseline_auc)
        optimized_aucs.append(optimized_auc)
    
    baseline_aucs = np.array(baseline_aucs)
    optimized_aucs = np.array(optimized_aucs)
    diff_aucs = optimized_aucs - baseline_aucs
    
    # Calculate p-value (one-sided: is optimized better?)
    p_value_auc = np.mean(diff_aucs <= 0)
    results['bootstrap_auc'] = {
        'baseline_mean': np.mean(baseline_aucs),
        'optimized_mean': np.mean(optimized_aucs),
        'diff_mean': np.mean(diff_aucs),
        'diff_std': np.std(diff_aucs),
        'p_value': p_value_auc,
        'ci_lower': np.percentile(diff_aucs, 2.5),
        'ci_upper': np.percentile(diff_aucs, 97.5)
    }
    
    print(f"\nBootstrap Test (AUC Comparison, n={n_bootstrap}):")
    print(f"  Baseline AUC: {np.mean(baseline_aucs):.4f} ± {np.std(baseline_aucs):.4f}")
    print(f"  Optimized AUC: {np.mean(optimized_aucs):.4f} ± {np.std(optimized_aucs):.4f}")
    print(f"  Difference: {np.mean(diff_aucs):.4f} ± {np.std(diff_aucs):.4f}")
    print(f"  95% CI: [{np.percentile(diff_aucs, 2.5):.4f}, {np.percentile(diff_aucs, 97.5):.4f}]")
    print(f"  p-value: {p_value_auc:.4f}")
    print(f"  Significant: {'Yes' if p_value_auc < 0.05 else 'No'} ({'***' if p_value_auc < 0.001 else '**' if p_value_auc < 0.01 else '*' if p_value_auc < 0.05 else 'ns'})")
    
    # 3. t-test for AUC difference
    t_stat, t_p = stats.ttest_1samp(diff_aucs, 0)
    results['t_test'] = {'statistic': t_stat, 'p_value': t_p}
    
    print(f"\nt-test (AUC Difference):")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {t_p:.4f}")
    print(f"  Significant: {'Yes' if t_p < 0.05 else 'No'}")
    
    return results

def timeseries_cv_evaluation(train_X, train_y, test_X, test_y):
    """Evaluate models using TimeSeriesSplit CV."""
    print("\n" + "=" * 60)
    print("2. TimeSeriesSplit Cross-Validation")
    print("=" * 60)
    
    # Use TimeSeriesSplit for more robust evaluation
    tscv = TimeSeriesSplit(n_splits=5)
    
    models = {}
    if XGBOOST_AVAILABLE:
        models['XGBoost (Conservative)'] = xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
            random_state=42, n_jobs=-1
        )
    
    models['Random Forest'] = RandomForestClassifier(
        n_estimators=300, max_depth=3, min_samples_split=50,
        min_samples_leaf=25, max_features='sqrt', max_samples=0.8,
        random_state=42, n_jobs=-1
    )
    
    cv_results = {}
    
    for name, model in models.items():
        print(f"\n{name}:")
        cv_aucs = []
        cv_accs = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(train_X)):
            X_train_fold = train_X[train_idx]
            X_val_fold = train_X[val_idx]
            y_train_fold = train_y[train_idx]
            y_val_fold = train_y[val_idx]
            
            model.fit(X_train_fold, y_train_fold)
            y_pred = model.predict(X_val_fold)
            y_proba = model.predict_proba(X_val_fold)[:, 1]
            
            acc = accuracy_score(y_val_fold, y_pred)
            auc = roc_auc_score(y_val_fold, y_proba)
            
            cv_aucs.append(auc)
            cv_accs.append(acc)
            
            print(f"  Fold {fold+1}: Acc={acc:.4f}, AUC={auc:.4f}")
        
        cv_results[name] = {
            'mean_auc': np.mean(cv_aucs),
            'std_auc': np.std(cv_aucs),
            'mean_acc': np.mean(cv_accs),
            'std_acc': np.std(cv_accs),
            'aucs': cv_aucs
        }
        
        print(f"  Mean: Acc={np.mean(cv_accs):.4f}±{np.std(cv_accs):.4f}, AUC={np.mean(cv_aucs):.4f}±{np.std(cv_aucs):.4f}")
    
    # Final test evaluation
    print(f"\nFinal Test Set Evaluation:")
    for name, model in models.items():
        model.fit(train_X, train_y)
        test_pred = model.predict(test_X)
        test_proba = model.predict_proba(test_X)[:, 1]
        test_acc = accuracy_score(test_y, test_pred)
        test_auc = roc_auc_score(test_y, test_proba)
        print(f"  {name}: Acc={test_acc:.4f}, AUC={test_auc:.4f}")
        cv_results[name]['test_acc'] = test_acc
        cv_results[name]['test_auc'] = test_auc
    
    return cv_results

def error_analysis(test_df, y_true, y_pred, y_proba):
    """Analyze prediction errors."""
    print("\n" + "=" * 60)
    print("3. Error Analysis")
    print("=" * 60)
    
    test_df = test_df.copy()
    test_df['Predicted'] = y_pred
    test_df['Predicted_Prob'] = y_proba
    test_df['Actual'] = y_true
    test_df['Error'] = (y_pred != y_true).astype(int)
    test_df['Error_Type'] = 'Correct'
    test_df.loc[(y_pred == 1) & (y_true == 0), 'Error_Type'] = 'False Positive'
    test_df.loc[(y_pred == 0) & (y_true == 1), 'Error_Type'] = 'False Negative'
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"                0      1")
    print(f"Actual  0    {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"        1    {cm[1,0]:5d}  {cm[1,1]:5d}")
    
    # Error statistics
    total_errors = np.sum(y_pred != y_true)
    false_positives = np.sum((y_pred == 1) & (y_true == 0))
    false_negatives = np.sum((y_pred == 0) & (y_true == 1))
    
    print(f"\nError Statistics:")
    print(f"  Total Errors: {total_errors} ({total_errors/len(y_true)*100:.2f}%)")
    print(f"  False Positives: {false_positives} ({false_positives/len(y_true)*100:.2f}%)")
    print(f"  False Negatives: {false_negatives} ({false_negatives/len(y_true)*100:.2f}%)")
    
    # Error by time period
    test_df['Year'] = test_df['Date'].dt.year
    test_df['Month'] = test_df['Date'].dt.month
    test_df['Quarter'] = test_df['Date'].dt.quarter
    
    print(f"\nError Rate by Year:")
    for year in sorted(test_df['Year'].unique()):
        year_data = test_df[test_df['Year'] == year]
        error_rate = year_data['Error'].mean()
        print(f"  {year}: {error_rate:.4f} ({year_data['Error'].sum()}/{len(year_data)} errors)")
    
    print(f"\nError Rate by Quarter:")
    for quarter in sorted(test_df['Quarter'].unique()):
        quarter_data = test_df[test_df['Quarter'] == quarter]
        error_rate = quarter_data['Error'].mean()
        print(f"  Q{quarter}: {error_rate:.4f} ({quarter_data['Error'].sum()}/{len(quarter_data)} errors)")
    
    # Error analysis by sentiment
    if 'Sentiment_Score' in test_df.columns:
        print(f"\nError Analysis by Sentiment:")
        error_data = test_df[test_df['Error'] == 1]
        correct_data = test_df[test_df['Error'] == 0]
        
        print(f"  Mean Sentiment (Errors): {error_data['Sentiment_Score'].mean():.4f}")
        print(f"  Mean Sentiment (Correct): {correct_data['Sentiment_Score'].mean():.4f}")
        print(f"  Difference: {error_data['Sentiment_Score'].mean() - correct_data['Sentiment_Score'].mean():.4f}")
    
    # Save error analysis
    error_df = test_df[['Date', 'Actual', 'Predicted', 'Predicted_Prob', 'Error', 'Error_Type']].copy()
    if 'Sentiment_Score' in test_df.columns:
        error_df['Sentiment_Score'] = test_df['Sentiment_Score']
    error_df.to_csv(os.path.join(OUTPUT_DIR, 'error_analysis.csv'), index=False)
    
    return error_df

def feature_importance_analysis(model, feature_names, X_test, y_test):
    """Analyze feature importance using SHAP."""
    print("\n" + "=" * 60)
    print("4. Feature Importance Analysis (SHAP)")
    print("=" * 60)
    
    if not SHAP_AVAILABLE:
        print("  ⚠️  SHAP not available. Using model's built-in feature importance.")
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n  Top 10 Features:")
            for idx, row in importance_df.head(10).iterrows():
                print(f"    {row['feature']:35s} {row['importance']:.4f}")
            
            importance_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'), index=False)
            return importance_df
        return None
    
    # SHAP analysis
    print("  Computing SHAP values (this may take a while)...")
    
    try:
        # Use a subset for faster computation
        sample_size = min(100, len(X_test))
        sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test[sample_indices]
        
        # Try different SHAP explainers
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        except:
            # Fallback to KernelExplainer if TreeExplainer fails
            print("    TreeExplainer failed, using KernelExplainer...")
            explainer = shap.KernelExplainer(model.predict_proba, X_sample[:20])
            shap_values = explainer.shap_values(X_sample[:50])
        
        # For binary classification, use the positive class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        use_shap = True
    except Exception as e:
        print(f"    SHAP computation failed: {e}")
        print("    Falling back to model feature importance...")
        use_shap = False
        shap_values = None
    
    if use_shap and shap_values is not None:
        try:
            # Summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'shap_summary_plot.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Bar plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'shap_bar_plot.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Mean absolute SHAP values
            mean_shap = np.abs(shap_values).mean(0)
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'shap_importance': mean_shap
            }).sort_values('shap_importance', ascending=False)
            
            print(f"\n  Top 10 Features (by mean |SHAP|):")
            for idx, row in importance_df.head(10).iterrows():
                print(f"    {row['feature']:35s} {row['shap_importance']:.4f}")
            
            importance_df.to_csv(os.path.join(OUTPUT_DIR, 'shap_importance.csv'), index=False)
            
            print(f"  ✓ SHAP plots saved to {OUTPUT_DIR}")
        except Exception as e:
            print(f"    SHAP plotting failed: {e}")
            use_shap = False
    
    if not use_shap:
        # Fallback to model feature importance
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n  Top 10 Features (by model importance):")
            for idx, row in importance_df.head(10).iterrows():
                print(f"    {row['feature']:35s} {row['importance']:.4f}")
            
            importance_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'), index=False)
        else:
            importance_df = None
    
    return importance_df

def temporal_analysis(test_df, y_true, y_pred, y_proba):
    """Analyze model performance over time."""
    print("\n" + "=" * 60)
    print("5. Temporal Analysis")
    print("=" * 60)
    
    test_df = test_df.copy()
    test_df['Predicted'] = y_pred
    test_df['Predicted_Prob'] = y_proba
    test_df['Actual'] = y_true
    test_df['Correct'] = (y_pred == y_true).astype(int)
    
    # Performance by month
    test_df['YearMonth'] = test_df['Date'].dt.to_period('M')
    
    monthly_perf = test_df.groupby('YearMonth').agg({
        'Correct': ['mean', 'count'],
        'Predicted_Prob': 'mean',
        'Actual': 'mean'
    }).reset_index()
    
    monthly_perf.columns = ['YearMonth', 'Accuracy', 'Count', 'Avg_Prob', 'Actual_Rate']
    monthly_perf['YearMonth'] = monthly_perf['YearMonth'].astype(str)
    
    print(f"\nMonthly Performance:")
    print(monthly_perf.to_string(index=False))
    
    monthly_perf.to_csv(os.path.join(OUTPUT_DIR, 'temporal_analysis_monthly.csv'), index=False)
    
    # Performance by quarter
    test_df['Quarter'] = test_df['Date'].dt.to_period('Q')
    quarterly_perf = test_df.groupby('Quarter').agg({
        'Correct': ['mean', 'count'],
        'Predicted_Prob': 'mean',
        'Actual': 'mean'
    }).reset_index()
    
    quarterly_perf.columns = ['Quarter', 'Accuracy', 'Count', 'Avg_Prob', 'Actual_Rate']
    quarterly_perf['Quarter'] = quarterly_perf['Quarter'].astype(str)
    
    print(f"\nQuarterly Performance:")
    print(quarterly_perf.to_string(index=False))
    
    quarterly_perf.to_csv(os.path.join(OUTPUT_DIR, 'temporal_analysis_quarterly.csv'), index=False)
    
    # Plot temporal performance
    plt.figure(figsize=(14, 6))
    monthly_perf['YearMonth'] = pd.to_datetime(monthly_perf['YearMonth'])
    plt.plot(monthly_perf['YearMonth'], monthly_perf['Accuracy'], marker='o', label='Accuracy')
    plt.axhline(y=0.5, color='r', linestyle='--', label='Random (0.5)')
    plt.xlabel('Date')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Over Time')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'temporal_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Temporal analysis plots saved to {OUTPUT_DIR}")
    
    return monthly_perf, quarterly_perf

def ablation_study(train_X, train_y, test_X, test_y, feature_names):
    """Systematic ablation study."""
    print("\n" + "=" * 60)
    print("6. Ablation Study")
    print("=" * 60)
    
    # Get feature groups
    sentiment_features = [f for f in feature_names if 'Sentiment' in f or 'Relevance' in f or 'Impact' in f or 'Expectation' in f]
    topic_features = [f for f in feature_names if 'Topic' in f and 'Interaction' not in f and 'MA7' not in f]
    interaction_features = [f for f in feature_names if 'Interaction' in f]
    trend_features = [f for f in feature_names if 'MA7' in f or 'MA3' in f or 'MA14' in f]
    market_features = [f for f in feature_names if 'Market' in f or 'Lag' in f]
    
    feature_groups = {
        'All Features': feature_names,
        'Sentiment Only': sentiment_features,
        'Topic Only': topic_features,
        'Interaction Only': interaction_features,
        'Trend Only': trend_features,
        'Market Only': market_features,
        'Sentiment + Topic': sentiment_features + topic_features,
        'Sentiment + Interaction': sentiment_features + interaction_features,
        'Sentiment + Trend': sentiment_features + trend_features,
        'No Sentiment': [f for f in feature_names if f not in sentiment_features],
        'No Topic': [f for f in feature_names if f not in topic_features],
        'No Interaction': [f for f in feature_names if f not in interaction_features],
    }
    
    # Filter out empty groups
    feature_groups = {k: v for k, v in feature_groups.items() if len(v) > 0}
    
    results = []
    
    if XGBOOST_AVAILABLE:
        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
            random_state=42, n_jobs=-1
        )
        
        for group_name, group_features in feature_groups.items():
            if len(group_features) == 0:
                continue
            
            # Get indices of features
            feature_indices = [feature_names.index(f) for f in group_features if f in feature_names]
            
            if len(feature_indices) == 0:
                continue
            
            X_train_subset = train_X[:, feature_indices]
            X_test_subset = test_X[:, feature_indices]
            
            model.fit(X_train_subset, train_y)
            train_pred = model.predict(X_train_subset)
            test_pred = model.predict(X_test_subset)
            test_proba = model.predict_proba(X_test_subset)[:, 1]
            
            train_acc = accuracy_score(train_y, train_pred)
            test_acc = accuracy_score(test_y, test_pred)
            test_auc = roc_auc_score(test_y, test_proba)
            
            results.append({
                'Feature_Group': group_name,
                'N_Features': len(feature_indices),
                'Train_Accuracy': train_acc,
                'Test_Accuracy': test_acc,
                'Test_AUC': test_auc,
                'Overfitting_Gap': train_acc - test_acc
            })
            
            print(f"  {group_name:30s} | Features: {len(feature_indices):3d} | Test AUC: {test_auc:.4f}")
    
    ablation_df = pd.DataFrame(results)
    ablation_df = ablation_df.sort_values('Test_AUC', ascending=False)
    
    ablation_df.to_csv(os.path.join(OUTPUT_DIR, 'ablation_study.csv'), index=False)
    
    print(f"\n  ✓ Ablation study results saved to {OUTPUT_DIR}/ablation_study.csv")
    
    return ablation_df

def main():
    print("=" * 60)
    print("Step 4: Comprehensive Analysis")
    print("=" * 60)
    print("Completing all mentor suggestions:")
    print("  1. Statistical significance tests")
    print("  2. TimeSeriesSplit CV")
    print("  3. Error analysis")
    print("  4. Feature importance (SHAP)")
    print("  5. Temporal analysis")
    print("  6. Ablation study")
    print("=" * 60)
    
    # Load and prepare data
    (train_X, test_X, train_y, test_y, 
     train_df, test_df, selected_features, scaler, top_k_indices) = load_and_prepare_data()
    
    # Train baseline and optimized models
    print("\nTraining models...")
    
    # Baseline: Simple Random Forest
    baseline_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    baseline_model.fit(train_X, train_y)
    baseline_pred = baseline_model.predict(test_X)
    baseline_proba = baseline_model.predict_proba(test_X)[:, 1]
    baseline_auc = roc_auc_score(test_y, baseline_proba)
    
    # Optimized: Conservative XGBoost
    if XGBOOST_AVAILABLE:
        optimized_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
            random_state=42, n_jobs=-1
        )
        optimized_model.fit(train_X, train_y)
        optimized_pred = optimized_model.predict(test_X)
        optimized_proba = optimized_model.predict_proba(test_X)[:, 1]
        optimized_auc = roc_auc_score(test_y, optimized_proba)
        
        print(f"  Baseline (RF): AUC = {baseline_auc:.4f}")
        print(f"  Optimized (XGBoost): AUC = {optimized_auc:.4f}")
        print(f"  Improvement: {optimized_auc - baseline_auc:.4f}")
    
    # Run all analyses
    if XGBOOST_AVAILABLE:
        stat_results = statistical_significance_test(
            test_y, baseline_pred, optimized_pred, 
            baseline_proba, optimized_proba
        )
    
    cv_results = timeseries_cv_evaluation(train_X, train_y, test_X, test_y)
    
    if XGBOOST_AVAILABLE:
        error_df = error_analysis(test_df, test_y, optimized_pred, optimized_proba)
        importance_df = feature_importance_analysis(
            optimized_model, selected_features, test_X, test_y
        )
        monthly_perf, quarterly_perf = temporal_analysis(
            test_df, test_y, optimized_pred, optimized_proba
        )
        ablation_df = ablation_study(
            train_X, train_y, test_X, test_y, selected_features
        )
    
    # Save summary
    summary = {
        'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'baseline_auc': float(baseline_auc) if XGBOOST_AVAILABLE else None,
        'optimized_auc': float(optimized_auc) if XGBOOST_AVAILABLE else None,
        'improvement': float(optimized_auc - baseline_auc) if XGBOOST_AVAILABLE else None,
    }
    
    if XGBOOST_AVAILABLE:
        summary['statistical_tests'] = stat_results
    
    import json
    with open(os.path.join(OUTPUT_DIR, 'analysis_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 60)
    print("✓ Comprehensive Analysis Complete!")
    print(f"  All results saved to: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()

