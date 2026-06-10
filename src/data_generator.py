import os
import numpy as np
import pandas as pd

def generate_customer_data(n_samples=1000, seed=42):
    np.random.seed(seed)
    
    # Target structure:
    # Customer ID, Age, Gender, Annual Income, Occupation, Location, Spending Score,
    # Purchase Frequency, Average Order Value, Total Purchases, Product Categories Purchased,
    # Customer Loyalty Score, Recency (for RFM)

    # We define 5 segments to give clustering algorithms real patterns to find:
    # 1. Premium High-Rollers (15%): High income, High spend, High AOV, High Loyalty
    # 2. Affluent Loyalists (20%): High income, Moderate spend, High AOV, High Loyalty, Low frequency (fewer, larger purchases)
    # 3. Sloppy Spenders (20%): Low/Moderate income, High spend, Low AOV, High frequency
    # 4. Value Seekers (25%): Moderate income, Moderate spend, Moderate AOV, Moderate Loyalty
    # 5. Frugal Savers (20%): Low income, Low spend, Low AOV, Low Loyalty, High recency

    data = []
    
    occupations = {
        "Premium High-Rollers": ["Executive", "Professional", "Engineer"],
        "Affluent Loyalists": ["Executive", "Professional", "Healthcare"],
        "Sloppy Spenders": ["Student", "Artist", "Retail", "Unemployed"],
        "Value Seekers": ["Healthcare", "Professional", "Teacher", "Writer"],
        "Frugal Savers": ["Student", "Retail", "Unemployed", "Retired"]
    }
    
    categories = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Books", "Sports & Outdoors"]
    locations = ["Urban", "Suburban", "Rural"]
    genders = ["Male", "Female"]
    
    for i in range(n_samples):
        cust_id = f"CUST-{i+1:04d}"
        gender = np.random.choice(genders, p=[0.48, 0.52])
        location = np.random.choice(locations, p=[0.45, 0.35, 0.20])
        
        # Determine segment
        segment_prob = [0.15, 0.20, 0.20, 0.25, 0.20]
        segment = np.random.choice(
            ["Premium High-Rollers", "Affluent Loyalists", "Sloppy Spenders", "Value Seekers", "Frugal Savers"],
            p=segment_prob
        )
        
        occupation = np.random.choice(occupations[segment])
        
        if segment == "Premium High-Rollers":
            age = int(np.random.normal(42, 8))
            annual_income = int(np.random.normal(130000, 15000))
            spending_score = int(np.random.normal(88, 6))
            purchase_frequency = int(np.random.normal(35, 6))
            avg_order_value = float(np.random.normal(320, 40))
            loyalty_score = int(np.random.normal(9, 1))
            recency = int(np.random.normal(12, 5))
            
            # Categories
            p_cat = [0.4, 0.3, 0.1, 0.05, 0.05, 0.1] # High on electronics & apparel
            
        elif segment == "Affluent Loyalists":
            age = int(np.random.normal(50, 10))
            annual_income = int(np.random.normal(110000, 12000))
            spending_score = int(np.random.normal(55, 10))
            purchase_frequency = int(np.random.normal(15, 4))
            avg_order_value = float(np.random.normal(250, 30))
            loyalty_score = int(np.random.normal(8, 1))
            recency = int(np.random.normal(45, 15))
            
            p_cat = [0.3, 0.1, 0.3, 0.05, 0.15, 0.1] # Home/Kitchen, Electronics
            
        elif segment == "Sloppy Spenders":
            age = int(np.random.normal(24, 4))
            annual_income = int(np.random.normal(35000, 8000))
            spending_score = int(np.random.normal(85, 7))
            purchase_frequency = int(np.random.normal(42, 8))
            avg_order_value = float(np.random.normal(45, 10))
            loyalty_score = int(np.random.normal(4, 1.5))
            recency = int(np.random.normal(15, 7))
            
            p_cat = [0.1, 0.4, 0.05, 0.35, 0.05, 0.05] # Apparel, Beauty
            
        elif segment == "Value Seekers":
            age = int(np.random.normal(38, 9))
            annual_income = int(np.random.normal(68000, 10000))
            spending_score = int(np.random.normal(50, 8))
            purchase_frequency = int(np.random.normal(22, 5))
            avg_order_value = float(np.random.normal(95, 15))
            loyalty_score = int(np.random.normal(6, 1.2))
            recency = int(np.random.normal(30, 10))
            
            p_cat = [0.15, 0.25, 0.25, 0.1, 0.15, 0.1] # Moderate spread
            
        else: # Frugal Savers
            age = int(np.random.normal(45, 12))
            annual_income = int(np.random.normal(28000, 6000))
            spending_score = int(np.random.normal(20, 8))
            purchase_frequency = int(np.random.normal(6, 2.5))
            avg_order_value = float(np.random.normal(30, 8))
            loyalty_score = int(np.random.normal(3, 1.5))
            recency = int(np.random.normal(150, 45))
            
            p_cat = [0.05, 0.1, 0.15, 0.05, 0.55, 0.1] # High on Books / Essentials
            
        # Bounds clipping
        age = max(18, min(80, age))
        annual_income = max(10000, annual_income)
        spending_score = max(1, min(100, spending_score))
        purchase_frequency = max(1, purchase_frequency)
        avg_order_value = round(max(5.0, avg_order_value), 2)
        loyalty_score = max(1, min(10, loyalty_score))
        recency = max(1, min(365, recency))
        
        # Calculate Total Purchases
        # In a real context: Total Purchases is historical, Purchase Frequency is annual rate
        total_purchases = int(purchase_frequency * (loyalty_score / 2.0 + np.random.uniform(0.5, 1.5)))
        total_purchases = max(1, total_purchases)
        
        # Select product categories purchased (between 1 and 3 categories based on probabilities)
        n_cats = np.random.choice([1, 2, 3], p=[0.5, 0.4, 0.1])
        selected_cats = np.random.choice(categories, size=n_cats, replace=False, p=p_cat)
        product_categories = ", ".join(selected_cats)
        
        # Ingestion dictionary
        data.append({
            "Customer ID": cust_id,
            "Age": age,
            "Gender": gender,
            "Annual Income": annual_income,
            "Occupation": occupation,
            "Location": location,
            "Spending Score": spending_score,
            "Purchase Frequency": purchase_frequency,
            "Average Order Value": avg_order_value,
            "Total Purchases": total_purchases,
            "Product Categories Purchased": product_categories,
            "Customer Loyalty Score": loyalty_score,
            "Recency": recency,
            "True Segment": segment # Used for verifying clustering performance later
        })
        
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    print("Generating synthetic customer dataset...")
    df = generate_customer_data(1000)
    
    # Create output directory
    os.makedirs("data", exist_ok=True)
    
    raw_path = os.path.join("data", "raw_customers.csv")
    df.to_csv(raw_path, index=False)
    
    print(f"Dataset successfully saved to {raw_path}")
    print(f"Dataset shape: {df.shape}")
    print("\nDataset Sample:")
    print(df.head())
    print("\nSegment counts:")
    print(df["True Segment"].value_counts())
