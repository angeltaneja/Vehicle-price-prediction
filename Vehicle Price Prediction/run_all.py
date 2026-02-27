"""
Master script to run the entire pipeline from data loading to prediction.
"""

import subprocess
import sys
from pathlib import Path

def run_script(script_name, description):
    """Run a Python script and handle errors."""
    print("\n" + "="*80)
    print(f"RUNNING: {description}")
    print("="*80)
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error in {description}")
        print(f"Error: {e}")
        return False
    except FileNotFoundError:
        print(f"\n✗ Script {script_name} not found!")
        return False

def main():
    """Run the complete ML pipeline."""
    print("="*80)
    print("VEHICLE PRICE PREDICTION - COMPLETE PIPELINE")
    print("="*80)
    
    scripts = [
        ("1_data_loading.py", "Data Loading"),
        ("2_data_cleaning.py", "Data Cleaning"),
        ("3_data_preprocessing.py", "Data Preprocessing"),
        ("4_model_training.py", "Model Training"),
        ("5_predict.py", "Prediction")
    ]
    
    # Create necessary directories
    Path("data").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    
    # Run each script in sequence
    for script, description in scripts:
        success = run_script(script, description)
        if not success:
            print(f"\nPipeline stopped at {description}")
            print("Please fix the error and rerun the pipeline.")
            sys.exit(1)
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print("\nAll steps completed successfully!")
    print("Check the 'data/' and 'models/' directories for outputs.")

if __name__ == "__main__":
    main()
