"""
Data Loading Module
This script downloads and loads the vehicle price prediction dataset.
"""

import pandas as pd
import os
import requests
from pathlib import Path

def download_dataset(url, save_path):
    """
    Download dataset from URL if not already present.
    
    Args:
        url: URL to download the dataset from
        save_path: Local path to save the dataset
    """
    if os.path.exists(save_path):
        print(f"Dataset already exists at {save_path}")
        return
    
    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Dataset downloaded successfully to {save_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

def load_data(data_path=None, url=None):
    """
    Load vehicle price dataset.
    
    Args:
        data_path: Path to local dataset file
        url: URL to download dataset from (if data_path doesn't exist)
    
    Returns:
        pandas DataFrame containing the dataset
    """
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # If no path provided, use default
    if data_path is None:
        data_path = data_dir / "vehicle_dataset.csv"
    
    # If file doesn't exist and URL is provided, download it
    if not os.path.exists(data_path) and url:
        download_dataset(url, data_path)
    
    # Load the dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please provide a valid path or URL.")
    
    print(f"Loading dataset from {data_path}...")
    
    # Try different encodings
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None
    
    for encoding in encodings:
        try:
            df = pd.read_csv(data_path, encoding=encoding)
            print(f"Successfully loaded dataset with {encoding} encoding")
            break
        except UnicodeDecodeError:
            continue
    
    if df is None:
        raise ValueError("Could not read the dataset with any standard encoding")
    
    print(f"\nDataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDataset Info:")
    print(df.info())
    print(f"\nBasic Statistics:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    # Using a publicly available vehicle dataset
    # This is a car price dataset from Kaggle (publicly accessible)
    dataset_url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/CarPrice.csv"
    
    print("=" * 60)
    print("VEHICLE PRICE PREDICTION - DATA LOADING")
    print("=" * 60)
    
    df = load_data(url=dataset_url)
    
    # Save loaded data for next steps
    output_path = Path("data") / "raw_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\nRaw data saved to {output_path}")
