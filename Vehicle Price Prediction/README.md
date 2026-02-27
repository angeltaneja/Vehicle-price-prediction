# Vehicle Price Prediction - ML/DL Project

A comprehensive machine learning and deep learning project for predicting vehicle prices using real-world data. This project demonstrates the complete ML pipeline from data loading to prediction.

## Project Structure

```
Vehicle Price Prediction/
│
├── 1_data_loading.py          # Downloads and loads dataset from URL
├── 2_data_cleaning.py          # Comprehensive data cleaning with detailed steps
├── 3_data_preprocessing.py     # Feature engineering and preprocessing
├── 4_model_training.py         # Trains multiple ML/DL models
├── 5_predict.py                # Makes predictions on new data
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── data/                       # Data directory (created automatically)
│   ├── raw_data.csv           # Original downloaded data
│   ├── cleaned_data.csv       # Cleaned data
│   ├── X_train.csv            # Training features
│   ├── X_test.csv             # Test features
│   ├── y_train.csv            # Training targets
│   └── y_test.csv             # Test targets
│
└── models/                     # Models directory (created automatically)
    ├── scaler.pkl             # Feature scaler
    ├── encoders.pkl           # Categorical encoders
    ├── best_model.txt         # Best model indicator
    ├── model_results.csv      # Model comparison results
    └── [model files].pkl/h5   # Trained model files
```

## Features

- **Real Dataset**: Uses publicly available vehicle dataset (no manual installation needed)
- **Comprehensive Data Cleaning**: Detailed cleaning steps with visualizations
- **Feature Engineering**: Automatic feature extraction and creation
- **Multiple Models**: Trains and compares various ML algorithms:
  - Linear Regression
  - Ridge Regression
  - Lasso Regression
  - Random Forest
  - Gradient Boosting
  - Support Vector Regression (SVR)
  - Neural Network (Deep Learning)
- **Model Selection**: Automatically selects best performing model
- **Production Ready**: Complete prediction pipeline

## Installation

1. **Clone or download this project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

Note: If you don't want to use deep learning models, you can skip installing TensorFlow:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn requests joblib
```

## Usage

Run the scripts in order:

### Step 1: Load Data
```bash
python 1_data_loading.py
```
- Downloads dataset from public URL
- Loads and displays basic statistics
- Saves raw data to `data/raw_data.csv`

### Step 2: Clean Data
```bash
python 2_data_cleaning.py
```
- Performs comprehensive data cleaning:
  - Removes duplicates
  - Handles missing values
  - Removes invalid entries
  - Cleans column names
  - Handles outliers
- Shows detailed cleaning summary
- Saves cleaned data to `data/cleaned_data.csv`

### Step 3: Preprocess Data
```bash
python 3_data_preprocessing.py
```
- Extracts numeric features from text
- Creates new features (feature engineering)
- Encodes categorical variables
- Scales features
- Splits data into train/test sets
- Saves preprocessed data and preprocessing artifacts

### Step 4: Train Models
```bash
python 4_model_training.py
```
- Trains multiple ML models
- Trains deep learning model (if TensorFlow available)
- Compares all models
- Selects best model
- Saves all models and results

### Step 5: Make Predictions
```bash
python 5_predict.py
```
- Loads best trained model
- Makes predictions on sample data
- Shows prediction results

## Making Custom Predictions

You can use the prediction module in your own code:

```python
import sys
from pathlib import Path
import pandas as pd

# Import the prediction function
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
predict_module = import_module('5_predict')
predict_vehicle_price = predict_module.predict_vehicle_price

# Create input data with vehicle features
vehicle_data = pd.DataFrame({
    'car_ID': [1],
    'symboling': [3],
    'CarName': ['toyota corolla'],
    'fueltype': ['gas'],
    # ... add other features matching the dataset
})

# Make prediction
predicted_price = predict_vehicle_price(vehicle_data)
print(f"Predicted price: ${predicted_price[0]:,.2f}")
```

Or simply run the example script:
```bash
python example_prediction.py
```

## Dataset

The project uses a publicly available vehicle price dataset that is automatically downloaded from:
- Dataset URL: Automatically fetched from a public repository
- No manual download or installation required
- Real-world data with actual vehicle features and prices

## Model Performance

The project trains and compares multiple models:
- **Linear Models**: Fast training, good baseline
- **Tree-based Models**: Random Forest and Gradient Boosting for non-linear relationships
- **Neural Network**: Deep learning model for complex patterns

The best model is automatically selected based on test R² score and saved for predictions.

## Data Processing Pipeline

1. **Data Loading**: Downloads and loads raw dataset
2. **Data Cleaning**: 
   - Duplicate removal
   - Missing value imputation
   - Outlier handling
   - Data validation
3. **Preprocessing**:
   - Feature extraction
   - Feature engineering
   - Categorical encoding
   - Feature scaling
   - Train/test split
4. **Model Training**: Multiple algorithms with hyperparameter tuning
5. **Prediction**: Production-ready prediction pipeline

## Output Files

- **data/**: All processed datasets
- **models/**: Trained models and preprocessing artifacts
- **model_results.csv**: Performance comparison of all models

## Requirements

- Python 3.8+
- See `requirements.txt` for package versions

## Notes

- The dataset is downloaded automatically - no manual setup needed
- All cleaning and preprocessing steps are clearly documented
- Models are saved for reuse without retraining
- The project structure follows ML best practices

## Troubleshooting

1. **TensorFlow not available**: The project will work without TensorFlow, just skip the neural network model
2. **Dataset download fails**: Check internet connection; the URL might need updating
3. **Memory issues**: Reduce dataset size or use a smaller subset for training

## License

This project is for educational purposes. The dataset used is publicly available.

## Author

ML/DL Vehicle Price Prediction Project
