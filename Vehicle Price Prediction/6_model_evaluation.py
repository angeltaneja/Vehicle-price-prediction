"""
Comprehensive Model Evaluation Script
Checks for accuracy, overfitting, underfitting, and other issues.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try to import deep learning libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    DL_AVAILABLE = True
except ImportError:
    DL_AVAILABLE = False

def load_model_results():
    """Load model performance results."""
    results_path = Path("models") / "model_results.csv"
    if not results_path.exists():
        raise FileNotFoundError("Model results not found. Please run 4_model_training.py first.")
    
    df = pd.read_csv(results_path)
    return df

def analyze_overfitting(results_df):
    """Analyze overfitting by comparing train vs test performance."""
    print("\n" + "="*80)
    print("OVERFITTING ANALYSIS")
    print("="*80)
    
    results_df['r2_gap'] = results_df['train_r2'] - results_df['test_r2']
    results_df['rmse_ratio'] = results_df['test_rmse'] / results_df['train_rmse']
    
    print("\nModel Overfitting Assessment:")
    print("-" * 80)
    print(f"{'Model':<25} {'R² Gap':<12} {'RMSE Ratio':<12} {'Status':<20}")
    print("-" * 80)
    
    for _, row in results_df.iterrows():
        r2_gap = row['r2_gap']
        rmse_ratio = row['rmse_ratio']
        
        # Determine status
        if r2_gap < 0.01:
            status = "[OK] Excellent"
        elif r2_gap < 0.05:
            status = "[OK] Good"
        elif r2_gap < 0.10:
            status = "[WARN] Moderate Overfitting"
        elif r2_gap < 0.20:
            status = "[WARN] Significant Overfitting"
        else:
            status = "[ERROR] Severe Overfitting"
        
        print(f"{row['model']:<25} {r2_gap:<12.4f} {rmse_ratio:<12.2f} {status:<20}")
    
    return results_df

def analyze_model_accuracy(results_df):
    """Analyze model accuracy and performance."""
    print("\n" + "="*80)
    print("MODEL ACCURACY ANALYSIS")
    print("="*80)
    
    # Sort by test R²
    results_sorted = results_df.sort_values('test_r2', ascending=False)
    
    print("\nModel Performance Ranking (by Test R²):")
    print("-" * 80)
    print(f"{'Rank':<6} {'Model':<25} {'Test R²':<12} {'Test RMSE':<12} {'Status':<20}")
    print("-" * 80)
    
    for idx, (_, row) in enumerate(results_sorted.iterrows(), 1):
        test_r2 = row['test_r2']
        
        if test_r2 >= 0.95:
            status = "[OK] Excellent"
        elif test_r2 >= 0.90:
            status = "[OK] Very Good"
        elif test_r2 >= 0.80:
            status = "[OK] Good"
        elif test_r2 >= 0.70:
            status = "[WARN] Acceptable"
        elif test_r2 >= 0.50:
            status = "[WARN] Poor"
        else:
            status = "[ERROR] Very Poor"
        
        print(f"{idx:<6} {row['model']:<25} {test_r2:<12.4f} {row['test_rmse']:<12.2f} {status:<20}")
    
    return results_sorted

def check_data_quality():
    """Check data quality and potential issues."""
    print("\n" + "="*80)
    print("DATA QUALITY CHECK")
    print("="*80)
    
    data_dir = Path("data")
    issues = []
    warnings_list = []
    
    # Check if data files exist
    required_files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    for file in required_files:
        if not (data_dir / file).exists():
            issues.append(f"❌ Missing file: {file}")
    
    # Check data sizes
    if (data_dir / "X_train.csv").exists():
        X_train = pd.read_csv(data_dir / "X_train.csv")
        X_test = pd.read_csv(data_dir / "X_test.csv")
        y_train = pd.read_csv(data_dir / "y_train.csv")
        y_test = pd.read_csv(data_dir / "y_test.csv")
        
        train_size = len(X_train)
        test_size = len(X_test)
        total_size = train_size + test_size
        test_ratio = test_size / total_size if total_size > 0 else 0
        
        print(f"\nDataset Size:")
        print(f"  Training samples: {train_size}")
        print(f"  Test samples: {test_size}")
        print(f"  Total samples: {total_size}")
        print(f"  Test ratio: {test_ratio:.2%}")
        
        if test_ratio < 0.15:
            warnings_list.append("[WARN] Test set is very small (<15%), may not be representative")
        elif test_ratio > 0.30:
            warnings_list.append("[WARN] Test set is large (>30%), consider using more data for training")
        
        # Check feature count
        feature_count = X_train.shape[1]
        print(f"\nFeature Count: {feature_count}")
        
        if feature_count > train_size:
            issues.append(f"[ERROR] More features ({feature_count}) than training samples ({train_size}) - high risk of overfitting!")
        elif feature_count > train_size * 0.5:
            warnings_list.append(f"[WARN] Feature count ({feature_count}) is high relative to samples ({train_size})")
        
        # Check for missing values
        if X_train.isnull().sum().sum() > 0:
            issues.append("[ERROR] Missing values found in training data")
        if X_test.isnull().sum().sum() > 0:
            issues.append("[ERROR] Missing values found in test data")
        
        # Check target distribution
        y_mean = y_train.iloc[:, 0].mean()
        y_std = y_train.iloc[:, 0].std()
        y_cv = y_std / y_mean if y_mean > 0 else 0  # Coefficient of variation
        
        print(f"\nTarget Variable Statistics:")
        print(f"  Mean: {y_mean:.2f}")
        print(f"  Std: {y_std:.2f}")
        print(f"  Coefficient of Variation: {y_cv:.2f}")
        
        if y_cv > 1.0:
            warnings_list.append("[WARN] High variance in target variable - may affect model stability")
    
    # Print issues
    if issues:
        print("\n[ERROR] CRITICAL ISSUES FOUND:")
        for issue in issues:
            print(f"  {issue}")
    
    if warnings_list:
        print("\n[WARN] WARNINGS:")
        for warning in warnings_list:
            print(f"  {warning}")
    
    if not issues and not warnings_list:
        print("\n[OK] No major data quality issues detected")
    
    return issues, warnings_list

def evaluate_best_model(results_df):
    """Evaluate the best model in detail."""
    print("\n" + "="*80)
    print("BEST MODEL DETAILED EVALUATION")
    print("="*80)
    
    best_model_name = results_df.loc[results_df['test_r2'].idxmax(), 'model']
    best_model_row = results_df[results_df['model'] == best_model_name].iloc[0]
    
    print(f"\nBest Model: {best_model_name}")
    print(f"  Test R²: {best_model_row['test_r2']:.4f}")
    print(f"  Test RMSE: {best_model_row['test_rmse']:.2f}")
    print(f"  Train R²: {best_model_row['train_r2']:.4f}")
    print(f"  Train RMSE: {best_model_row['train_rmse']:.2f}")
    
    # Calculate overfitting metrics
    r2_gap = best_model_row['train_r2'] - best_model_row['test_r2']
    rmse_ratio = best_model_row['test_rmse'] / best_model_row['train_rmse']
    
    print(f"\nGeneralization Metrics:")
    print(f"  R² Gap (Train - Test): {r2_gap:.4f}")
    print(f"  RMSE Ratio (Test/Train): {rmse_ratio:.2f}")
    
    # Assessment
    print(f"\nAssessment:")
    if r2_gap < 0.05 and best_model_row['test_r2'] > 0.90:
        print("  [OK] EXCELLENT: Model shows good generalization with high accuracy")
    elif r2_gap < 0.10 and best_model_row['test_r2'] > 0.85:
        print("  [OK] GOOD: Model performs well with acceptable overfitting")
    elif r2_gap < 0.15:
        print("  [WARN] MODERATE: Some overfitting detected but still usable")
    else:
        print("  [ERROR] POOR: Significant overfitting - model may not generalize well")
    
    return best_model_name, best_model_row

def check_svr_issue(results_df):
    """Check if SVR has issues."""
    print("\n" + "="*80)
    print("SVR MODEL ANALYSIS")
    print("="*80)
    
    svr_row = results_df[results_df['model'] == 'SVR']
    if len(svr_row) > 0:
        svr_row = svr_row.iloc[0]
        test_r2 = svr_row['test_r2']
        
        print(f"\nSVR Performance:")
        print(f"  Test R²: {test_r2:.4f}")
        print(f"  Test RMSE: {svr_row['test_rmse']:.2f}")
        
        if test_r2 < 0.20:
            print("\n  [ERROR] SVR is severely underfitting!")
            print("  Possible causes:")
            print("    - Inappropriate hyperparameters (C, gamma)")
            print("    - Features need better scaling")
            print("    - Kernel type may not be suitable")
            print("    - Dataset too small for SVR")
            print("  Recommendation: Consider removing SVR or tuning hyperparameters")
        else:
            print("  [WARN] SVR performance is poor but not critical")

def generate_final_verdict(results_df, issues, warnings_list):
    """Generate final verdict on model quality."""
    print("\n" + "="*80)
    print("FINAL VERDICT")
    print("="*80)
    
    best_model_name = results_df.loc[results_df['test_r2'].idxmax(), 'model']
    best_model_row = results_df[results_df['model'] == best_model_name].iloc[0]
    
    test_r2 = best_model_row['test_r2']
    r2_gap = best_model_row['train_r2'] - best_model_row['test_r2']
    
    score = 0
    verdict_parts = []
    
    # Score based on accuracy
    if test_r2 >= 0.95:
        score += 3
        verdict_parts.append("[OK] Excellent accuracy (R² >= 0.95)")
    elif test_r2 >= 0.90:
        score += 2
        verdict_parts.append("[OK] Very good accuracy (R² >= 0.90)")
    elif test_r2 >= 0.85:
        score += 1
        verdict_parts.append("[OK] Good accuracy (R² >= 0.85)")
    else:
        verdict_parts.append("[WARN] Accuracy could be improved (R² < 0.85)")
    
    # Score based on overfitting
    if r2_gap < 0.05:
        score += 2
        verdict_parts.append("[OK] Excellent generalization (minimal overfitting)")
    elif r2_gap < 0.10:
        score += 1
        verdict_parts.append("[OK] Good generalization (acceptable overfitting)")
    else:
        verdict_parts.append("[WARN] Some overfitting detected")
    
    # Score based on data quality
    if not issues:
        score += 1
        verdict_parts.append("[OK] No critical data quality issues")
    else:
        verdict_parts.append("[ERROR] Data quality issues found")
    
    print(f"\nModel Quality Score: {score}/6")
    print(f"\nAssessment:")
    for part in verdict_parts:
        print(f"  {part}")
    
    print(f"\n{'='*80}")
    if score >= 5:
        print("[OK] VERDICT: MODEL IS GOOD - Ready for production use")
        print("   The model shows excellent performance with good generalization.")
    elif score >= 3:
        print("[OK] VERDICT: MODEL IS ACCEPTABLE - Can be used with minor improvements")
        print("   The model performs well but could benefit from optimization.")
    else:
        print("[WARN] VERDICT: MODEL NEEDS IMPROVEMENT - Not ready for production")
        print("   Significant issues detected. Review and improve before deployment.")
    print(f"{'='*80}")

def main():
    """Run comprehensive model evaluation."""
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    # Load results
    try:
        results_df = load_model_results()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return
    
    # Run analyses
    results_df = analyze_overfitting(results_df)
    results_sorted = analyze_model_accuracy(results_df)
    issues, warnings_list = check_data_quality()
    best_model_name, best_model_row = evaluate_best_model(results_df)
    check_svr_issue(results_df)
    
    # Final verdict
    generate_final_verdict(results_df, issues, warnings_list)
    
    # Save detailed report
    report_path = Path("models") / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write("MODEL EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Test R²: {best_model_row['test_r2']:.4f}\n")
        f.write(f"Test RMSE: {best_model_row['test_rmse']:.2f}\n")
        f.write(f"R² Gap: {best_model_row['train_r2'] - best_model_row['test_r2']:.4f}\n")
        f.write(f"\nIssues Found: {len(issues)}\n")
        f.write(f"Warnings: {len(warnings_list)}\n")
    
    print(f"\nDetailed report saved to: {report_path}")

if __name__ == "__main__":
    main()
