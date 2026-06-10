import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_and_engineer_features(raw_data_path="data/raw_customers.csv", output_data_path="data/cleaned_customers.csv", models_dir="models"):
    print(f"Reading raw data from {raw_data_path}...")
    df = pd.read_csv(raw_data_path)
    
    # 1. Data Cleaning
    # Handle missing values (check if any)
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"Found {missing_count} missing values. Handling them...")
        # Numeric: Fill with median, Categorical: Fill with mode
        for col in df.columns:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    
    # Remove duplicates
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        print(f"Removing {duplicate_count} duplicate records...")
        df = df.drop_duplicates()
        
    # 2. Feature Engineering: RFM (Recency, Frequency, Monetary)
    # Recency: Already generated as 'Recency' (days since last purchase)
    # Frequency: Already generated as 'Purchase Frequency' (annual rate)
    # Monetary: Annual Order Value * Purchase Frequency (representing annual monetary spend)
    df["Monetary"] = df["Average Order Value"] * df["Purchase Frequency"]
    
    # Calculate R, F, M Scores (1 to 5, where 5 is the best)
    # Recency: lower is better, so we reverse the bins
    df["R_Score"] = pd.qcut(df["Recency"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    # Frequency: higher is better
    df["F_Score"] = pd.qcut(df["Purchase Frequency"], q=5, labels=[1, 2, 3, 4, 5], duplicates='drop').astype(int)
    # Monetary: higher is better
    df["M_Score"] = pd.qcut(df["Monetary"], q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    # RFM Cell and RFM Score
    df["RFM_Cell"] = df["R_Score"].astype(str) + df["F_Score"].astype(str) + df["M_Score"].astype(str)
    df["RFM_Score"] = df["R_Score"] + df["F_Score"] + df["M_Score"]
    
    # RFM Segment naming
    def get_rfm_segment(row):
        score = row["RFM_Score"]
        r = row["R_Score"]
        f = row["F_Score"]
        m = row["M_Score"]
        
        if score >= 13 or (r >= 4 and f >= 4 and m >= 4):
            return "Champions"
        elif score >= 10:
            return "Loyal Customers"
        elif r >= 4 and f <= 2:
            return "Recent Customers"
        elif r <= 2 and f >= 4:
            return "Cant Lose Them / At Risk"
        elif r <= 2 and f <= 2:
            return "Lost / Churning"
        else:
            return "Average Shopper"
            
    df["RFM_Segment"] = df.apply(get_rfm_segment, axis=1)
    
    # 3. Feature Engineering: Customer Lifetime Value (CLV)
    # Simple CLV: Annual Monetary Spend * Expected Lifespan
    # Lifespan: derived from Loyalty Score (e.g. Loyalty Score * 0.8 + 1)
    df["Estimated Lifespan Years"] = df["Customer Loyalty Score"] * 0.8 + 1.0
    df["CLV"] = df["Monetary"] * df["Estimated Lifespan Years"]
    df["CLV"] = df["CLV"].round(2)
    
    # 4. Preparing Features for Clustering
    # Select features that will be used by the clustering model
    clustering_features = [
        "Age", 
        "Annual Income", 
        "Spending Score", 
        "Purchase Frequency", 
        "Average Order Value", 
        "Customer Loyalty Score"
    ]
    
    # Create the models output directory
    os.makedirs(models_dir, exist_ok=True)
    
    # Scale numerical features
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[clustering_features])
    
    # Create a DataFrame of scaled features
    scaled_cols = [f"{col}_Scaled" for col in clustering_features]
    df_scaled = pd.DataFrame(scaled_array, columns=scaled_cols, index=df.index)
    
    # Concatenate scaled features back to the main dataframe
    df_enriched = pd.concat([df, df_scaled], axis=1)
    
    # Encode Categorical Variables for modeling/analysis reference (Gender, Location, Occupation)
    # In this pipeline, we will save the LabelEncoders for deployment/dashboard prediction
    encoders = {}
    categorical_cols = ["Gender", "Location", "Occupation"]
    for col in categorical_cols:
        le = LabelEncoder()
        df_enriched[f"{col}_Encoded"] = le.fit_transform(df_enriched[col])
        encoders[col] = le
        
    # Save the scaler and encoders for Streamlit prediction usage
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(models_dir, "encoders.pkl"))
    print(f"Preprocessors saved to {models_dir}/")
    
    # Save cleaned data
    os.makedirs(os.path.dirname(output_data_path), exist_ok=True)
    df_enriched.to_csv(output_data_path, index=False)
    print(f"Cleaned and enriched dataset saved to {output_data_path}")
    print(f"Enriched dataset shape: {df_enriched.shape}")
    
    return df_enriched

if __name__ == "__main__":
    preprocess_and_engineer_features()
