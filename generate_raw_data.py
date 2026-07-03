import os
import pandas as pd
import numpy as np
import urllib.request

def main():
    print("Step 1: Downloading original Mall Customers dataset...")
    url = "https://raw.githubusercontent.com/kennedykwangari/Mall-Customer-Segmentation-Data/master/Mall_Customers.csv"
    original_csv_path = "mall_customers.csv"
    
    try:
        urllib.request.urlretrieve(url, original_csv_path)
        print(f"Original dataset saved to: {original_csv_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # Load dataset
    df = pd.read_csv(original_csv_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1. Inject duplicate rows (5 duplicates)
    print("Injecting duplicate rows...")
    dup_indices = np.random.choice(df.index, size=5, replace=False)
    duplicates = df.loc[dup_indices].copy()
    # Update customer IDs for duplicates to keep them realistic, or keep them identical
    # Let's keep them completely identical to simulate exact duplicate rows
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # 2. Inject missing values (approx 5% missing in Age, Annual Income, Spending Score)
    print("Injecting missing values...")
    for col in ["Age", "Annual Income (k$)", "Spending Score (1-100)"]:
        mask = np.random.rand(len(df)) < 0.05
        df.loc[mask, col] = np.nan
        
    # 3. Inject inconsistent formatting in categorical 'Gender' column
    # Standard values: 'Male', 'Female'
    # Inconsistent values: 'male', 'female', 'M', 'F', '  Female  '
    print("Injecting inconsistent formatting in Gender...")
    gender_mapping = {
        'Male': ['Male', 'male', 'M', ' Male '],
        'Female': ['Female', 'female', 'F', ' Female ']
    }
    
    for idx in df.index:
        gender = df.loc[idx, 'Gender']
        if pd.notna(gender):
            # 20% chance of being inconsistent
            if np.random.rand() < 0.20:
                df.loc[idx, 'Gender'] = np.random.choice(gender_mapping[gender])
                
    # 4. Inject outliers
    print("Injecting outliers...")
    outliers = pd.DataFrame([
        # Negative Age, extremely high Spending Score
        {"CustomerID": 901, "Gender": "M", "Age": -5, "Annual Income (k$)": 50, "Spending Score (1-100)": 150},
        # Extremely high age, extremely high Annual Income
        {"CustomerID": 902, "Gender": "Female", "Age": 120, "Annual Income (k$)": 450, "Spending Score (1-100)": 85},
        # Negative Annual Income, negative Spending Score
        {"CustomerID": 903, "Gender": "female", "Age": 32, "Annual Income (k$)": -15, "Spending Score (1-100)": -10}
    ])
    df = pd.concat([df, outliers], ignore_index=True)
    
    # Shuffle dataframe slightly to mix duplicates and outliers
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save the messy raw dataset
    raw_csv_path = "mall_customers_raw.csv"
    df.to_csv(raw_csv_path, index=False)
    print(f"Messy raw dataset saved to: {raw_csv_path}")
    print(f"Final raw dataset shape: {df.shape}")
    print(f"Missing values count:\n{df.isnull().sum()}")
    print(f"Unique Gender values: {df['Gender'].unique()}")
    
if __name__ == "__main__":
    main()
