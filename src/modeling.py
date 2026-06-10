import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score

def run_clustering_pipeline(data_path="data/cleaned_customers.csv", models_dir="models"):
    print(f"Loading preprocessed data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Feature columns for clustering
    clustering_features = [
        "Age_Scaled", 
        "Annual Income_Scaled", 
        "Spending Score_Scaled", 
        "Purchase Frequency_Scaled", 
        "Average Order Value_Scaled", 
        "Customer Loyalty Score_Scaled"
    ]
    
    X = df[clustering_features].values
    
    # 1. Elbow Method & Silhouette Scores for K-Means (k=2 to 10)
    print("Evaluating K-Means for k=2 to 10...")
    kmeans_metrics = []
    
    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        inertia = float(kmeans.inertia_)
        sil_score = float(silhouette_score(X, labels))
        
        kmeans_metrics.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": sil_score
        })
        print(f"k={k} | Inertia: {inertia:.2f} | Silhouette Score: {sil_score:.4f}")
        
    # Save the metrics to a JSON file for the dashboard
    metrics_path = os.path.join(os.path.dirname(data_path), "clustering_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(kmeans_metrics, f, indent=4)
    print(f"Clustering metrics saved to {metrics_path}")
    
    # 2. Optimal Model: K-Means with k=5
    print("\nTraining final K-Means model with k=5...")
    kmeans_optimal = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans_labels = kmeans_optimal.fit_predict(X)
    
    # Save the model
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(kmeans_optimal, os.path.join(models_dir, "kmeans_model.pkl"))
    print(f"Final K-Means model serialized to {models_dir}/kmeans_model.pkl")
    
    # Append K-Means labels to dataframe
    df["Cluster"] = kmeans_labels
    
    # 3. Model Comparisons: Hierarchical Clustering (Agglomerative, k=5)
    print("\nEvaluating Hierarchical Clustering (k=5)...")
    hierarchical = AgglomerativeClustering(n_clusters=5)
    hierarchical_labels = hierarchical.fit_predict(X)
    hierarchical_sil = silhouette_score(X, hierarchical_labels)
    print(f"Hierarchical Clustering Silhouette Score: {hierarchical_sil:.4f}")
    df["Cluster_Hierarchical"] = hierarchical_labels
    
    # 4. Model Comparisons: DBSCAN
    print("Evaluating DBSCAN...")
    # Standard eps/min_samples tuning for scaled 6D features
    dbscan = DBSCAN(eps=0.8, min_samples=8)
    dbscan_labels = dbscan.fit_predict(X)
    n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise_dbscan = list(dbscan_labels).count(-1)
    print(f"DBSCAN: found {n_clusters_dbscan} clusters and {n_noise_dbscan} noise points.")
    
    if n_clusters_dbscan > 1:
        # Calculate silhouette score for non-noise points
        non_noise_mask = dbscan_labels != -1
        if np.sum(non_noise_mask) > 10:
            dbscan_sil = silhouette_score(X[non_noise_mask], dbscan_labels[non_noise_mask])
            print(f"DBSCAN Silhouette Score (excluding noise): {dbscan_sil:.4f}")
        else:
            dbscan_sil = -1.0
    else:
        dbscan_sil = -1.0
    df["Cluster_DBSCAN"] = dbscan_labels
    
    # Save a comparison summary for the dashboard
    comparison_metrics = {
        "kmeans": {
            "silhouette": float(silhouette_score(X, kmeans_labels)),
            "n_clusters": 5
        },
        "hierarchical": {
            "silhouette": float(hierarchical_sil),
            "n_clusters": 5
        },
        "dbscan": {
            "silhouette": float(dbscan_sil),
            "n_clusters": int(n_clusters_dbscan),
            "noise_points": int(n_noise_dbscan)
        }
    }
    with open(os.path.join(os.path.dirname(data_path), "model_comparison.json"), "w") as f:
        json.dump(comparison_metrics, f, indent=4)
        
    # 5. Cluster Profiling and Auto-Naming
    # We profile the K-Means clusters and map them to business-friendly names
    # Features to look at: Annual Income, Spending Score, Customer Loyalty Score, Purchase Frequency, Average Order Value
    raw_features = ["Annual Income", "Spending Score", "Customer Loyalty Score", "Purchase Frequency", "Average Order Value", "Age"]
    cluster_means = df.groupby("Cluster")[raw_features].mean()
    
    print("\nCluster Centroids (Raw Means):")
    print(cluster_means)
    
    # We assign segment names by evaluating these averages
    # Let's map them logically:
    # - Lowest income -> Frugal Savers (or Sloppy Spenders if Spending Score is high)
    # - Highest income, high spending score -> Premium High-Rollers
    # - High income, moderate spending score -> Affluent Loyalists
    # - Moderate income, moderate spending score -> Value Seekers
    # - Moderate/low income, high spending score -> Sloppy Spenders
    
    segment_mapping = {}
    
    # Determine segment for each cluster based on centroid properties
    for cluster_id in range(5):
        means = cluster_means.loc[cluster_id]
        income = means["Annual Income"]
        spend = means["Spending Score"]
        loyalty = means["Customer Loyalty Score"]
        freq = means["Purchase Frequency"]
        aov = means["Average Order Value"]
        
        if income > 95000 and spend > 75:
            name = "Premium High-Rollers"
        elif income > 90000 and spend <= 75:
            name = "Affluent Loyalists"
        elif income < 55000 and spend > 70:
            name = "Sloppy Spenders"
        elif income < 45000 and spend <= 45:
            name = "Frugal Savers"
        else:
            name = "Value Seekers"
            
        segment_mapping[cluster_id] = name
        
    # If there are duplicates or unassigned names due to boundary issues, resolve them explicitly
    # Check if we mapped all 5 names uniquely
    mapped_names = list(segment_mapping.values())
    unique_names = set(mapped_names)
    
    if len(unique_names) < 5:
        # Fallback if dynamic thresholds fail (which shouldn't happen for our controlled seed, but good for safety)
        print("Warning: Dynamic thresholds did not map unique names. Applying rank-based fallback mapping.")
        # Rank by Income
        income_ranks = cluster_means["Annual Income"].sort_values().index.tolist()
        # income_ranks[0] (lowest income)
        # We can map based on:
        # - Highest income cluster with high spend -> Premium High-Rollers
        # - Highest income cluster with lower spend -> Affluent Loyalists
        # - Lowest income cluster with low spend -> Frugal Savers
        # - Lowest income cluster with high spend -> Sloppy Spenders
        # - Middle income cluster -> Value Seekers
        
        # Let's find the two highest income clusters:
        high_inc_1 = income_ranks[4]
        high_inc_2 = income_ranks[3]
        if cluster_means.loc[high_inc_1]["Spending Score"] > cluster_means.loc[high_inc_2]["Spending Score"]:
            segment_mapping[high_inc_1] = "Premium High-Rollers"
            segment_mapping[high_inc_2] = "Affluent Loyalists"
        else:
            segment_mapping[high_inc_1] = "Affluent Loyalists"
            segment_mapping[high_inc_2] = "Premium High-Rollers"
            
        # Let's find the two lowest income clusters:
        low_inc_1 = income_ranks[0]
        low_inc_2 = income_ranks[1]
        if cluster_means.loc[low_inc_1]["Spending Score"] > cluster_means.loc[low_inc_2]["Spending Score"]:
            segment_mapping[low_inc_1] = "Sloppy Spenders"
            segment_mapping[low_inc_2] = "Frugal Savers"
        else:
            segment_mapping[low_inc_1] = "Frugal Savers"
            segment_mapping[low_inc_2] = "Sloppy Spenders"
            
        # Middle income:
        segment_mapping[income_ranks[2]] = "Value Seekers"
        
    print(f"\nFinal Cluster to Segment Mapping: {segment_mapping}")
    
    # Save the mapping for Streamlit
    with open(os.path.join(models_dir, "segment_mapping.json"), "w") as f:
        # Convert keys to strings for JSON serializability
        json.dump({str(k): v for k, v in segment_mapping.items()}, f, indent=4)
        
    df["Segment Name"] = df["Cluster"].map(segment_mapping)
    
    # Save the final dataset back with clustering labels
    df.to_csv(data_path, index=False)
    print(f"\nUpdated dataset with cluster labels saved to {data_path}")
    
    # Calculate accuracy against true segments (since we generated the data)
    # We can match cluster names to True Segment to see how well our clustering worked!
    correct_matches = (df["Segment Name"] == df["True Segment"]).sum()
    match_rate = correct_matches / len(df)
    print(f"Clustering overlap with original data-generating personas: {match_rate*100:.2f}%")
    
    return df

if __name__ == "__main__":
    run_clustering_pipeline()
