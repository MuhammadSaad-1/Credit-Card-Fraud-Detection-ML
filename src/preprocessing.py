import pandas as pd
import os

def load_data(filepath):
    """
    Load dataset from a CSV file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")
    df = pd.read_csv(filepath, index_col=0)
    return df

def preprocess_data(df):
    """
    Basic preprocessing:
    - Drop exact duplicate rows if any
    - Convert trans_date_trans_time and dob to datetime objects
    """
    df = df.drop_duplicates().copy()
    
    if 'trans_date_trans_time' in df.columns:
        df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    if 'dob' in df.columns:
        df['dob'] = pd.to_datetime(df['dob'])
        
    return df
