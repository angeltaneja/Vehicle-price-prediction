"""
Model Training Module
This script trains multiple ML/DL models for vehicle price prediction.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Try to import deep learning libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    DL_AVAILABLE = True
except ImportError:
    DL_AVAILABLE = False
    print("TensorFlow not available. Deep learning models will be skipped.")
    print("Install with: pip install tensorflow")

def evaluate_model(y_true, y_pred, model_name):
    """Evaluate model performance."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  R² Score: {r2:.4f}")
    
    return {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

def train_ml_models(X_train, y_train, X_test, y_test):
    """Train multiple machine learning models."""
    print("\n" + "="*80)
    print("TRAINING MACHINE LEARNING MODELS")
    print("="*80)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR': SVR(kernel='rbf', C=100, gamma='scale')
    }
    
    trained_models = {}
    results = []
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        print(f"{'='*60}")
        
        try:
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Evaluate
            print("\nTraining Set:")
            train_results = evaluate_model(y_train, y_train_pred, f"{name} (Train)")
            
            print("\nTest Set:")
            test_results = evaluate_model(y_test, y_test_pred, f"{name} (Test)")
            
            # Store model and results
            trained_models[name] = model
            results.append({
                'model': name,
                'train_rmse': train_results['rmse'],
                'test_rmse': test_results['rmse'],
                'train_r2': train_results['r2'],
                'test_r2': test_results['r2']
            })
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            continue
    
    return trained_models, results

def build_dl_model(input_dim):
    """Build a deep learning model for regression."""
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)  # Output layer for regression
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_dl_model(X_train, y_train, X_test, y_test):
    """Train deep learning model."""
    if not DL_AVAILABLE:
        return None, None
    
    print("\n" + "="*80)
    print("TRAINING DEEP LEARNING MODEL")
    print("="*80)
    
    input_dim = X_train.shape[1]
    
    # Build model
    print("\nBuilding neural network architecture...")
    model = build_dl_model(input_dim)
    print(model.summary())
    
    # Train model
    print("\nTraining neural network...")
    
    # Create models directory if it doesn't exist
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Create callbacks - handle different TensorFlow versions
    use_checkpoint = False
    callbacks_list = [
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
    ]
    
    # EarlyStopping with restore_best_weights (available in TF 2.11+)
    # For older versions, we'll use ModelCheckpoint instead
    try:
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=10, 
            restore_best_weights=True,
            verbose=1
        )
        callbacks_list.insert(0, early_stop)
    except TypeError:
        # For older TensorFlow versions, use ModelCheckpoint
        checkpoint_path = models_dir / 'best_dl_model.h5'
        checkpoint = keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            verbose=1
        )
        callbacks_list = [early_stop, checkpoint]
        use_checkpoint = True
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        verbose=1,
        callbacks=callbacks_list
    )
    
    # Load best weights if using ModelCheckpoint
    if use_checkpoint:
        try:
            checkpoint_path = models_dir / 'best_dl_model.h5'
            if checkpoint_path.exists():
                model.load_weights(str(checkpoint_path))
                print("Loaded best model weights from checkpoint.")
        except Exception as e:
            print(f"Note: Could not load checkpoint weights: {e}")
    
    # Evaluate
    print("\nEvaluating deep learning model...")
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    y_test_pred = model.predict(X_test, verbose=0).flatten()
    
    print("\nTraining Set:")
    train_results = evaluate_model(y_train, y_train_pred, "Neural Network (Train)")
    
    print("\nTest Set:")
    test_results = evaluate_model(y_test, y_test_pred, "Neural Network (Test)")
    
    results = {
        'model': 'Neural Network',
        'train_rmse': train_results['rmse'],
        'test_rmse': test_results['rmse'],
        'train_r2': train_results['r2'],
        'test_r2': test_results['r2']
    }
    
    return model, results

def compare_models(results_df):
    """Compare all models and select the best one."""
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    # Sort by test R² score
    results_df = results_df.sort_values('test_r2', ascending=False)
    
    print("\nModel Performance Summary (sorted by Test R²):")
    print("-" * 80)
    print(f"{'Model':<25} {'Train R²':<12} {'Test R²':<12} {'Test RMSE':<12}")
    print("-" * 80)
    
    for _, row in results_df.iterrows():
        print(f"{row['model']:<25} {row['train_r2']:<12.4f} {row['test_r2']:<12.4f} {row['test_rmse']:<12.2f}")
    
    best_model = results_df.iloc[0]['model']
    print(f"\n{'='*80}")
    print(f"BEST MODEL: {best_model}")
    print(f"  Test R²: {results_df.iloc[0]['test_r2']:.4f}")
    print(f"  Test RMSE: {results_df.iloc[0]['test_rmse']:.2f}")
    print(f"{'='*80}")
    
    return best_model

if __name__ == "__main__":
    # Load preprocessed data
    data_dir = Path("data")
    
    print("=" * 80)
    print("VEHICLE PRICE PREDICTION - MODEL TRAINING")
    print("=" * 80)
    
    # Check if preprocessed data exists
    required_files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    for file in required_files:
        if not (data_dir / file).exists():
            print(f"Error: {data_dir / file} not found. Please run 3_data_preprocessing.py first.")
            exit(1)
    
    # Load data
    print("\nLoading preprocessed data...")
    try:
        X_train = pd.read_csv(data_dir / "X_train.csv")
        X_test = pd.read_csv(data_dir / "X_test.csv")
        y_train = pd.read_csv(data_dir / "y_train.csv").iloc[:, 0]
        y_test = pd.read_csv(data_dir / "y_test.csv").iloc[:, 0]
    except Exception as e:
        print(f"Error loading data files: {e}")
        print("Please ensure you have run 3_data_preprocessing.py successfully.")
        exit(1)
    
    # Convert to numpy arrays and ensure numeric types
    X_train = X_train.values.astype(np.float32)
    X_test = X_test.values.astype(np.float32)
    y_train = y_train.values.astype(np.float32)
    y_test = y_test.values.astype(np.float32)
    
    # Check for NaN or Inf values
    if np.isnan(X_train).any() or np.isinf(X_train).any():
        print("Warning: NaN or Inf values found in X_train. Filling with 0.")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    if np.isnan(X_test).any() or np.isinf(X_test).any():
        print("Warning: NaN or Inf values found in X_test. Filling with 0.")
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    
    if np.isnan(y_train).any() or np.isinf(y_train).any():
        print("Warning: NaN or Inf values found in y_train. Filling with median.")
        median_val = np.nanmedian(y_train)
        y_train = np.nan_to_num(y_train, nan=median_val, posinf=median_val, neginf=median_val)
    
    if np.isnan(y_test).any() or np.isinf(y_test).any():
        print("Warning: NaN or Inf values found in y_test. Filling with median.")
        median_val = np.nanmedian(y_test)
        y_test = np.nan_to_num(y_test, nan=median_val, posinf=median_val, neginf=median_val)
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Feature count: {X_train.shape[1]}")
    
    # Train ML models
    ml_models, ml_results = train_ml_models(X_train, y_train, X_test, y_test)
    
    # Train DL model
    dl_model = None
    dl_results = None
    if DL_AVAILABLE:
        dl_model, dl_results = train_dl_model(X_train, y_train, X_test, y_test)
    
    # Combine results
    all_results = pd.DataFrame(ml_results)
    if dl_results:
        all_results = pd.concat([all_results, pd.DataFrame([dl_results])], ignore_index=True)
    
    # Compare models
    best_model_name = compare_models(all_results)
    
    # Save all models
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print(f"\nSaving models to {models_dir}...")
    
    # Save ML models
    for name, model in ml_models.items():
        model_path = models_dir / f"{name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, model_path)
        print(f"  Saved {name} to {model_path}")
    
    # Save DL model
    if dl_model:
        dl_model_path = models_dir / "neural_network.h5"
        dl_model.save(dl_model_path)
        print(f"  Saved Neural Network to {dl_model_path}")
    
    # Save best model indicator
    best_model_path = models_dir / "best_model.txt"
    with open(best_model_path, 'w') as f:
        f.write(best_model_name)
    
    # Save results
    results_path = models_dir / "model_results.csv"
    all_results.to_csv(results_path, index=False)
    print(f"\nModel comparison results saved to {results_path}")
    
    print("\n" + "="*80)
    print("MODEL TRAINING COMPLETE!")
    print("="*80)
