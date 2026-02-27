"""
Data Preprocessing Module
This script performs feature engineering and data preprocessing for model training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

def identify_target_column(df):
    """Identify the target (price) column."""
    price_columns = [col for col in df.columns if 'price' in col.lower() or 'cost' in col.lower()]
    if price_columns:
        return price_columns[0]
    # If no obvious price column, assume last column or a common name
    if 'price' in df.columns:
        return 'price'
    return df.columns[-1]

def encode_categorical_features(df, categorical_columns):
    """
    Encode categorical features using Label Encoding and One-Hot Encoding.
    
    Args:
        df: DataFrame with categorical columns
        categorical_columns: List of categorical column names
    
    Returns:
        DataFrame with encoded features and encoders dictionary
    """
    df_encoded = df.copy()
    encoders = {}
    
    print("\n" + "="*60)
    print("CATEGORICAL FEATURE ENCODING")
    print("="*60)
    
    for col in categorical_columns:
        if col in df_encoded.columns:
            # Use Label Encoding for ordinal-like features
            # Use One-Hot Encoding for nominal features with few categories
            unique_count = df_encoded[col].nunique()
            
            if unique_count <= 10:  # One-hot encode if <= 10 categories
                print(f"\nOne-hot encoding '{col}' ({unique_count} unique values)")
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded = df_encoded.drop(columns=[col])
                encoders[col] = {'type': 'onehot', 'columns': list(dummies.columns)}
            else:  # Label encode if > 10 categories
                print(f"\nLabel encoding '{col}' ({unique_count} unique values)")
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                encoders[col] = {'type': 'label', 'encoder': le}
    
    return df_encoded, encoders

def extract_numeric_features(df):
    """Extract numeric features from text columns (e.g., '2000cc' -> 2000)."""
    print("\n" + "="*60)
    print("EXTRACTING NUMERIC FEATURES FROM TEXT")
    print("="*60)
    
    df_processed = df.copy()
    
    for col in df_processed.select_dtypes(include=['object']).columns:
        # Try to extract numbers from text
        numeric_values = df_processed[col].astype(str).str.extract(r'(\d+\.?\d*)')
        # Check if any numeric values were extracted (not all null)
        if numeric_values is not None and not numeric_values.isnull().all().all():
            new_col_name = f"{col}_numeric"
            df_processed[new_col_name] = pd.to_numeric(numeric_values[0], errors='coerce')
            non_null_count = df_processed[new_col_name].notna().sum()
            if non_null_count > len(df_processed) * 0.5:  # If >50% have numeric values
                print(f"  Extracted numeric feature from '{col}' -> '{new_col_name}' ({non_null_count} values)")
    
    return df_processed

def create_features(df):
    """Create new features through feature engineering."""
    print("\n" + "="*60)
    print("FEATURE ENGINEERING")
    print("="*60)
    
    df_features = df.copy()
    
    # Example: If we have year and current year, calculate age
    year_cols = [col for col in df_features.columns if 'year' in col.lower()]
    if year_cols:
        year_col = year_cols[0]
        current_year = pd.Timestamp.now().year
        if df_features[year_col].dtype in [np.int64, np.float64]:
            df_features['vehicle_age'] = current_year - df_features[year_col]
            print(f"  Created 'vehicle_age' feature from '{year_col}'")
    
    # Example: If we have multiple numeric features, create ratios
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    
    # Create interaction features if we have relevant columns
    if 'horsepower' in [col.lower() for col in df_features.columns]:
        hp_col = [col for col in df_features.columns if 'horsepower' in col.lower()][0]
        if 'weight' in [col.lower() for col in df_features.columns]:
            weight_col = [col for col in df_features.columns if 'weight' in col.lower()][0]
            df_features['hp_to_weight_ratio'] = df_features[hp_col] / (df_features[weight_col] + 1)
            print(f"  Created 'hp_to_weight_ratio' feature")
    
    return df_features

def preprocess_data(df, target_column=None):
    """
    Complete preprocessing pipeline.
    
    Args:
        df: Cleaned DataFrame
        target_column: Name of target column (if None, will be auto-detected)
    
    Returns:
        X: Features
        y: Target
        X_train, X_test, y_train, y_test: Train/test splits
        scaler: Fitted scaler
        encoders: Dictionary of encoders
    """
    print("\n" + "="*80)
    print("STARTING DATA PREPROCESSING")
    print("="*80)
    
    df_processed = df.copy()
    
    # Step 1: Identify target column
    if target_column is None:
        target_column = identify_target_column(df_processed)
    print(f"\n[STEP 1] Target column identified: '{target_column}'")
    
    if target_column not in df_processed.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe")
    
    # Step 2: Extract numeric features from text
    print("\n[STEP 2] Extracting numeric features from text columns...")
    df_processed = extract_numeric_features(df_processed)
    
    # Step 3: Feature engineering
    print("\n[STEP 3] Creating new features...")
    df_processed = create_features(df_processed)
    
    # Step 4: Separate features and target
    y = df_processed[target_column].copy()
    X = df_processed.drop(columns=[target_column])
    
    # Remove ID columns if present (but not carwidth which is a feature)
    id_cols = [col for col in X.columns if (col.lower() == 'car_id' or col.lower() == 'id' or 'carid' in col.lower()) and 'width' not in col.lower()]
    if id_cols:
        print(f"\n[STEP 4] Removing ID columns: {id_cols}")
        X = X.drop(columns=id_cols)
    
    # Step 5: Handle categorical features
    print("\n[STEP 5] Encoding categorical features...")
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    X_encoded, encoders = encode_categorical_features(X, categorical_cols)
    
    # Step 6: Handle remaining missing values
    print("\n[STEP 6] Handling remaining missing values...")
    # Fill numeric columns with median
    numeric_cols = X_encoded.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if X_encoded[col].isnull().sum() > 0:
            median_val = X_encoded[col].median()
            X_encoded[col] = X_encoded[col].fillna(median_val)
    
    # Step 7: Scale features
    print("\n[STEP 7] Scaling features...")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_encoded),
        columns=X_encoded.columns,
        index=X_encoded.index
    )
    
    # Step 8: Train-test split
    print("\n[STEP 8] Creating train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    
    # Summary
    print("\n" + "="*80)
    print("PREPROCESSING SUMMARY")
    print("="*80)
    print(f"Original features: {len(df.columns)}")
    print(f"Final features: {X_scaled.shape[1]}")
    print(f"Target variable: {target_column}")
    print(f"Target statistics:")
    print(f"  Mean: {y.mean():.2f}")
    print(f"  Std: {y.std():.2f}")
    print(f"  Min: {y.min():.2f}")
    print(f"  Max: {y.max():.2f}")
    
    return X_scaled, y, X_train, X_test, y_train, y_test, scaler, encoders, target_column

if __name__ == "__main__":
    # Load cleaned data
    data_path = Path("data") / "cleaned_data.csv"
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Please run 2_data_cleaning.py first.")
        exit(1)
    
    print("=" * 80)
    print("VEHICLE PRICE PREDICTION - DATA PREPROCESSING")
    print("=" * 80)
    
    df = pd.read_csv(data_path)
    X, y, X_train, X_test, y_train, y_test, scaler, encoders, target_col = preprocess_data(df)
    
    # Save preprocessed data
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    X_train.to_csv(data_dir / "X_train.csv", index=False)
    X_test.to_csv(data_dir / "X_test.csv", index=False)
    y_train.to_csv(data_dir / "y_train.csv", index=False)
    y_test.to_csv(data_dir / "y_test.csv", index=False)
    
    # Save scaler and encoders
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    with open(models_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    with open(models_dir / "encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    
    print(f"\nPreprocessed data saved to data/ directory")
    print(f"Scaler and encoders saved to models/ directory")
