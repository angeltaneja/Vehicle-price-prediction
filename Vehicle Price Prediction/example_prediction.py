"""
Example script showing how to use the prediction module.
"""

import sys
import pandas as pd
from pathlib import Path

# Add current directory to path to import the prediction module
sys.path.insert(0, str(Path(__file__).parent))

# Import prediction function
from importlib import import_module
predict_module = import_module('5_predict')
predict_vehicle_price = predict_module.predict_vehicle_price

def example_prediction():
    """Example of making predictions on new vehicle data."""
    
    print("="*80)
    print("EXAMPLE: Making Predictions on New Vehicle Data")
    print("="*80)
    
    # Example 1: Single vehicle prediction
    print("\nExample 1: Predicting price for a single vehicle")
    print("-" * 80)
    
    # Create sample vehicle data (adjust features based on your dataset)
    vehicle_data = pd.DataFrame({
        'car_ID': [1],
        'symboling': [3],
        'CarName': ['toyota corolla'],
        'fueltype': ['gas'],
        'aspiration': ['std'],
        'doornumber': ['four'],
        'carbody': ['sedan'],
        'drivewheel': ['fwd'],
        'enginelocation': ['front'],
        'wheelbase': [95.0],
        'carlength': [165.0],
        'carwidth': [65.0],
        'carheight': [55.0],
        'curbweight': [2500],
        'enginetype': ['ohc'],
        'cylindernumber': ['four'],
        'enginesize': [120],
        'fuelsystem': ['mpfi'],
        'boreratio': [3.5],
        'stroke': [2.8],
        'compressionratio': [9.0],
        'horsepower': [100],
        'peakrpm': [5500],
        'citympg': [25],
        'highwaympg': [30]
    })
    
    try:
        predictions = predict_vehicle_price(vehicle_data)
        print(f"\nPredicted price: ${predictions[0]:,.2f}")
    except Exception as e:
        print(f"\nError making prediction: {e}")
        print("\nNote: Make sure you have run the complete pipeline first:")
        print("  1. python 1_data_loading.py")
        print("  2. python 2_data_cleaning.py")
        print("  3. python 3_data_preprocessing.py")
        print("  4. python 4_model_training.py")
    
    # Example 2: Multiple vehicles
    print("\n\nExample 2: Predicting prices for multiple vehicles")
    print("-" * 80)
    
    # Load sample from test data if available
    data_dir = Path("data")
    if (data_dir / "cleaned_data.csv").exists():
        df = pd.read_csv(data_dir / "cleaned_data.csv")
        
        # Remove target column
        price_cols = [col for col in df.columns if 'price' in col.lower()]
        if price_cols:
            sample_data = df.drop(columns=[price_cols[0]]).head(3)
            
            try:
                predictions = predict_vehicle_price(sample_data)
                
                # Show comparison if actual prices available
                if price_cols:
                    actual = df[price_cols[0]].head(3).values
                    print("\nPrediction Results:")
                    for i, (pred, act) in enumerate(zip(predictions, actual)):
                        error = abs(pred - act)
                        error_pct = (error / act) * 100 if act > 0 else 0
                        print(f"\nVehicle {i+1}:")
                        print(f"  Predicted: ${pred:,.2f}")
                        print(f"  Actual:    ${act:,.2f}")
                        print(f"  Error:     ${error:,.2f} ({error_pct:.2f}%)")
            except Exception as e:
                print(f"Error: {e}")
        else:
            print("Could not find price column in dataset")
    else:
        print("Cleaned data not found. Run the data cleaning script first.")

if __name__ == "__main__":
    example_prediction()
