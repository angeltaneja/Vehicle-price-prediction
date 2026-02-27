"""
Data Cleaning Module
This script performs comprehensive data cleaning on the vehicle dataset.
Shows all cleaning steps performed.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def show_cleaning_summary(before, after, step_name):
    """Display summary of cleaning step."""
    print(f"\n{'='*60}")
    print(f"CLEANING STEP: {step_name}")
    print(f"{'='*60}")
    print(f"Before: {before.shape[0]} rows, {before.shape[1]} columns")
    print(f"After: {after.shape[0]} rows, {after.shape[1]} columns")
    print(f"Rows removed: {before.shape[0] - after.shape[0]}")
    print(f"Columns removed: {before.shape[1] - after.shape[1]}")

def check_missing_values(df):
    """Check and display missing values."""
    print("\n" + "="*60)
    print("MISSING VALUES ANALYSIS")
    print("="*60)
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing Count': missing.values,
        'Missing Percentage': missing_percent.values
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    if len(missing_df) > 0:
        print(missing_df.to_string(index=False))
    else:
        print("No missing values found!")
    
    return missing_df

def check_duplicates(df):
    """Check for duplicate rows."""
    print("\n" + "="*60)
    print("DUPLICATE ROWS ANALYSIS")
    print("="*60)
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")
    return duplicates

def check_outliers(df, numeric_columns):
    """Check for outliers using IQR method."""
    print("\n" + "="*60)
    print("OUTLIER DETECTION (IQR Method)")
    print("="*60)
    outlier_info = {}
    
    for col in numeric_columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_count = len(outliers)
        outlier_percent = (outlier_count / len(df)) * 100
        
        if outlier_count > 0:
            outlier_info[col] = {
                'count': outlier_count,
                'percent': outlier_percent,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            print(f"\n{col}:")
            print(f"  Outliers: {outlier_count} ({outlier_percent:.2f}%)")
            print(f"  Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    return outlier_info

def clean_data(df):
    """
    Perform comprehensive data cleaning.
    
    Args:
        df: Raw pandas DataFrame
    
    Returns:
        Cleaned pandas DataFrame
    """
    print("\n" + "="*80)
    print("STARTING DATA CLEANING PROCESS")
    print("="*80)
    
    df_cleaned = df.copy()
    original_shape = df_cleaned.shape
    
    # Step 1: Remove duplicate rows
    print("\n[STEP 1] Removing duplicate rows...")
    duplicates_before = df_cleaned.duplicated().sum()
    df_cleaned = df_cleaned.drop_duplicates()
    show_cleaning_summary(df, df_cleaned, "Remove Duplicates")
    print(f"Removed {duplicates_before} duplicate rows")
    
    # Step 2: Handle missing values
    print("\n[STEP 2] Handling missing values...")
    missing_before = df_cleaned.isnull().sum().sum()
    
    # For numeric columns, fill with median
    numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_cleaned[col].isnull().sum() > 0:
            median_val = df_cleaned[col].median()
            df_cleaned[col].fillna(median_val, inplace=True)
            print(f"  Filled missing values in '{col}' with median: {median_val:.2f}")
    
    # For categorical columns, fill with mode
    categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_cleaned[col].isnull().sum() > 0:
            mode_val = df_cleaned[col].mode()[0] if len(df_cleaned[col].mode()) > 0 else 'Unknown'
            df_cleaned[col].fillna(mode_val, inplace=True)
            print(f"  Filled missing values in '{col}' with mode: {mode_val}")
    
    missing_after = df_cleaned.isnull().sum().sum()
    print(f"  Total missing values before: {missing_before}")
    print(f"  Total missing values after: {missing_after}")
    
    # Step 3: Remove rows with invalid target values (price <= 0 or null)
    print("\n[STEP 3] Removing invalid target values...")
    # Try to identify price column
    price_columns = [col for col in df_cleaned.columns if 'price' in col.lower() or 'cost' in col.lower()]
    if price_columns:
        price_col = price_columns[0]
        invalid_before = len(df_cleaned)
        df_cleaned = df_cleaned[df_cleaned[price_col] > 0]
        invalid_after = len(df_cleaned)
        print(f"  Removed {invalid_before - invalid_after} rows with invalid prices")
    
    # Step 4: Clean column names (remove spaces, special characters)
    print("\n[STEP 4] Cleaning column names...")
    df_cleaned.columns = df_cleaned.columns.str.strip().str.replace(' ', '_').str.lower()
    print(f"  Column names cleaned")
    
    # Step 5: Remove columns with too many missing values (>50%)
    print("\n[STEP 5] Removing columns with excessive missing values...")
    threshold = 0.5
    cols_to_drop = []
    for col in df_cleaned.columns:
        missing_pct = df_cleaned[col].isnull().sum() / len(df_cleaned)
        if missing_pct > threshold:
            cols_to_drop.append(col)
            print(f"  Dropping '{col}' ({missing_pct*100:.1f}% missing)")
    
    if cols_to_drop:
        df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    
    # Step 6: Handle outliers (cap extreme values instead of removing)
    print("\n[STEP 6] Handling outliers (capping extreme values)...")
    for col in numeric_cols:
        if col in df_cleaned.columns:
            Q1 = df_cleaned[col].quantile(0.25)
            Q3 = df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Don't cap the target variable
            if col not in price_columns:
                outliers_low = (df_cleaned[col] < lower_bound).sum()
                outliers_high = (df_cleaned[col] > upper_bound).sum()
                
                if outliers_low > 0 or outliers_high > 0:
                    df_cleaned[col] = df_cleaned[col].clip(lower=lower_bound, upper=upper_bound)
                    print(f"  Capped outliers in '{col}': {outliers_low + outliers_high} values")
    
    # Final summary
    print("\n" + "="*80)
    print("CLEANING SUMMARY")
    print("="*80)
    print(f"Original shape: {original_shape}")
    print(f"Cleaned shape: {df_cleaned.shape}")
    print(f"Rows removed: {original_shape[0] - df_cleaned.shape[0]}")
    print(f"Columns removed: {original_shape[1] - df_cleaned.shape[1]}")
    
    # Display final data quality metrics
    print("\n" + "="*80)
    print("FINAL DATA QUALITY METRICS")
    print("="*80)
    check_missing_values(df_cleaned)
    check_duplicates(df_cleaned)
    
    return df_cleaned

if __name__ == "__main__":
    # Load raw data
    data_path = Path("data") / "raw_data.csv"
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Please run 1_data_loading.py first.")
        exit(1)
    
    print("=" * 80)
    print("VEHICLE PRICE PREDICTION - DATA CLEANING")
    print("=" * 80)
    
    df = pd.read_csv(data_path)
    df_cleaned = clean_data(df)
    
    # Save cleaned data
    output_path = Path("data") / "cleaned_data.csv"
    df_cleaned.to_csv(output_path, index=False)
    print(f"\nCleaned data saved to {output_path}")
