"""
Prediction Module
This script loads trained models and makes predictions on new data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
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

def load_preprocessing_artifacts():
    """Load scaler and encoders."""
    models_dir = Path("models")
    
    with open(models_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    with open(models_dir / "encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    
    return scaler, encoders

def load_best_model():
    """Load the best trained model."""
    models_dir = Path("models")
    
    # Read which model is best
    with open(models_dir / "best_model.txt", "r") as f:
        best_model_name = f.read().strip()
    
    # Load the model
    if best_model_name == "Neural Network":
        if DL_AVAILABLE:
            model = keras.models.load_model(models_dir / "neural_network.h5")
        else:
            raise ImportError("TensorFlow not available. Cannot load neural network model.")
    else:
        model_path = models_dir / f"{best_model_name.lower().replace(' ', '_')}.pkl"
        model = joblib.load(model_path)
    
    return model, best_model_name

def extract_numeric_features(df):
    """Extract numeric features from text columns (same as training)."""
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
                pass  # Keep the feature
    
    return df_processed

def create_features(df):
    """Create new features through feature engineering (same as training)."""
    df_features = df.copy()
    
    # Example: If we have year and current year, calculate age
    year_cols = [col for col in df_features.columns if 'year' in col.lower()]
    if year_cols:
        year_col = year_cols[0]
        current_year = pd.Timestamp.now().year
        if df_features[year_col].dtype in [np.int64, np.float64]:
            df_features['vehicle_age'] = current_year - df_features[year_col]
    
    # Example: If we have multiple numeric features, create ratios
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    
    # Create interaction features if we have relevant columns
    if 'horsepower' in [col.lower() for col in df_features.columns]:
        hp_col = [col for col in df_features.columns if 'horsepower' in col.lower()][0]
        if 'weight' in [col.lower() for col in df_features.columns]:
            weight_col = [col for col in df_features.columns if 'weight' in col.lower()][0]
            df_features['hp_to_weight_ratio'] = df_features[hp_col] / (df_features[weight_col] + 1)
    
    return df_features

def preprocess_input_data(df, encoders, scaler):
    """
    Preprocess input data using the same transformations as training.
    
    Args:
        df: Input DataFrame with raw features
        encoders: Dictionary of encoders used during training
        scaler: Scaler used during training
    
    Returns:
        Preprocessed DataFrame ready for prediction
    """
    df_processed = df.copy()
    
    # Clean column names (same as training)
    df_processed.columns = df_processed.columns.str.strip().str.replace(' ', '_').str.lower()
    
    # Step 1: Extract numeric features from text (same as training)
    df_processed = extract_numeric_features(df_processed)
    
    # Step 2: Feature engineering (same as training)
    df_processed = create_features(df_processed)
    
    # Step 3: Remove ID columns (same as training)
    id_cols = [col for col in df_processed.columns if (col.lower() == 'car_id' or col.lower() == 'id' or 'carid' in col.lower()) and 'width' not in col.lower()]
    if id_cols:
        df_processed = df_processed.drop(columns=id_cols)
    
    # Step 4: Apply same encoding transformations
    for col, encoder_info in encoders.items():
        if col in df_processed.columns:
            if encoder_info['type'] == 'onehot':
                # One-hot encoding
                dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
                # Ensure all expected columns exist
                for expected_col in encoder_info['columns']:
                    if expected_col not in dummies.columns:
                        dummies[expected_col] = 0
                # Only keep the columns that were in training
                dummies = dummies.reindex(columns=encoder_info['columns'], fill_value=0)
                df_processed = pd.concat([df_processed, dummies], axis=1)
                df_processed = df_processed.drop(columns=[col])
            elif encoder_info['type'] == 'label':
                # Label encoding
                le = encoder_info['encoder']
                # Handle unseen categories
                df_processed[col] = df_processed[col].astype(str)
                unique_values = df_processed[col].unique()
                known_classes = set(le.classes_)
                for val in unique_values:
                    if val not in known_classes:
                        # Replace with most common class
                        df_processed[col] = df_processed[col].replace(val, le.classes_[0])
                df_processed[col] = le.transform(df_processed[col])
    
    # Step 5: Handle remaining missing values (same as training)
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_processed[col].isnull().sum() > 0:
            median_val = df_processed[col].median()
            df_processed[col] = df_processed[col].fillna(median_val)
    
    # Step 6: Get only numeric columns for scaling
    X_numeric = df_processed.select_dtypes(include=[np.number])
    
    # Step 7: Scale features - need to match feature order from training
    # Load training features to get the exact column order
    try:
        X_train = pd.read_csv(Path("data") / "X_train.csv")
        # Reindex to match training feature order
        X_numeric = X_numeric.reindex(columns=X_train.columns, fill_value=0)
    except:
        pass  # If can't load, proceed with current order
    
    # Scale features
    df_scaled = pd.DataFrame(
        scaler.transform(X_numeric),
        columns=X_numeric.columns,
        index=X_numeric.index
    )
    
    return df_scaled

def predict_vehicle_price(input_data, model=None, model_name=None):
    """
    Predict vehicle price for given input data.
    
    Args:
        input_data: DataFrame or dict with vehicle features
        model: Trained model (if None, will load best model)
        model_name: Name of model to use (if None, will use best model)
    
    Returns:
        Predicted prices
    """
    print("=" * 80)
    print("VEHICLE PRICE PREDICTION")
    print("=" * 80)
    
    # Convert dict to DataFrame if needed
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    elif not isinstance(input_data, pd.DataFrame):
        raise ValueError("input_data must be a DataFrame or dict")
    
    print(f"\nInput data shape: {input_data.shape}")
    print(f"Input features: {list(input_data.columns)}")
    
    # Load preprocessing artifacts
    print("\nLoading preprocessing artifacts...")
    scaler, encoders = load_preprocessing_artifacts()
    
    # Load model if not provided
    if model is None:
        print("Loading best trained model...")
        model, model_name = load_best_model()
        print(f"Using model: {model_name}")
    
    # Preprocess input data
    print("\nPreprocessing input data...")
    X_processed = preprocess_input_data(input_data, encoders, scaler)
    
    # Ensure feature order matches training (already done in preprocess_input_data, but double-check)
    try:
        X_train = pd.read_csv(Path("data") / "X_train.csv")
        # Ensure exact column match
        missing_cols = set(X_train.columns) - set(X_processed.columns)
        extra_cols = set(X_processed.columns) - set(X_train.columns)
        
        if missing_cols:
            print(f"  Adding missing columns: {list(missing_cols)[:5]}...")
            for col in missing_cols:
                X_processed[col] = 0
        
        if extra_cols:
            print(f"  Removing extra columns: {list(extra_cols)[:5]}...")
            X_processed = X_processed.drop(columns=list(extra_cols))
        
        # Reindex to match exact order
        X_processed = X_processed.reindex(columns=X_train.columns, fill_value=0)
    except Exception as e:
        print(f"  Warning: Could not match feature order: {e}")
    
    print(f"Processed features shape: {X_processed.shape}")
    
    # Make predictions
    print("\nMaking predictions...")
    if model_name == "Neural Network" or (hasattr(model, 'predict') and len(model.predict(X_processed.iloc[:1].values).shape) > 1):
        predictions = model.predict(X_processed.values, verbose=0)
        if len(predictions.shape) > 1:
            predictions = predictions.flatten()
    else:
        predictions = model.predict(X_processed)
    
    print(f"\n{'='*80}")
    print("PREDICTIONS")
    print(f"{'='*80}")
    for i, pred in enumerate(predictions):
        print(f"Vehicle {i+1}: ${pred:,.2f}")
    
    return predictions

if __name__ == "__main__":
    # Example: Make predictions on test data
    print("Loading test data for prediction example...")
    
    data_dir = Path("data")
    if (data_dir / "cleaned_data.csv").exists():
        # Load a sample from cleaned data
        df = pd.read_csv(data_dir / "cleaned_data.csv")
        
        # Remove target column for prediction
        price_cols = [col for col in df.columns if 'price' in col.lower()]
        if price_cols:
            sample_data = df.drop(columns=[price_cols[0]]).head(5)
        else:
            sample_data = df.head(5)
        
        print("\nMaking predictions on sample data...")
        predictions = predict_vehicle_price(sample_data)
        
        # Compare with actual if available
        if price_cols:
            actual = df[price_cols[0]].head(5).values
            print(f"\n{'='*80}")
            print("PREDICTION vs ACTUAL COMPARISON")
            print(f"{'='*80}")
            for i, (pred, act) in enumerate(zip(predictions, actual)):
                error = abs(pred - act)
                error_pct = (error / act) * 100 if act > 0 else 0
                print(f"Vehicle {i+1}:")
                print(f"  Predicted: ${pred:,.2f}")
                print(f"  Actual:    ${act:,.2f}")
                print(f"  Error:     ${error:,.2f} ({error_pct:.2f}%)")
    else:
        print("Cleaned data not found. Please run previous scripts first.")
        print("\nExample usage:")
        print("  from predict import predict_vehicle_price")
        print("  import pandas as pd")
        print("  ")
        print("  # Create input data")
        print("  vehicle_data = pd.DataFrame({")
        print("      'feature1': [value1],")
        print("      'feature2': [value2],")
        print("      # ... other features")
        print("  })")
        print("  ")
        print("  # Make prediction")
        print("  price = predict_vehicle_price(vehicle_data)")
