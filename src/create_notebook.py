import os
import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # Title & Overview
    cells.append(nbf.v4.new_markdown_cell(
        "# Customer Segmentation and Behavioral Analytics\n"
        "This notebook documents the data analysis, feature engineering, and unsupervised machine learning clustering models used to group customers based on purchasing behavior, demographics, and loyalty. We will investigate K-Means, Hierarchical Clustering, and DBSCAN."
    ))
    
    # Cell 2: Imports
    cells.append(nbf.v4.new_code_cell(
        "import os\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN\n"
        "from sklearn.metrics import silhouette_score\n"
        "from scipy.cluster.hierarchy import dendrogram, linkage\n"
        "\n"
        "# Set styling\n"
        "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n"
        "sns.set_theme(style=\"whitegrid\")\n"
        "pd.set_option('display.max_columns', None)"
    ))
    
    # Cell 3: Load raw data
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Load raw customer data\n"
        "We begin by importing the raw synthetic customer dataset."
    ))
    cells.append(nbf.v4.new_code_cell(
        "df_raw = pd.read_csv('../data/raw_customers.csv')\n"
        "print(f\"Dataset shape: {df_raw.shape}\")\n"
        "df_raw.head()"
    ))
    
    # Cell 4: EDA Distribution plots
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Exploratory Data Analysis (EDA)\n"
        "Let's visualize the key features: Age, Annual Income, Spending Score, and Purchase Frequency."
    ))
    cells.append(nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(2, 2, figsize=(16, 12))\n"
        "\n"
        "sns.histplot(df_raw['Age'], kde=True, ax=axes[0,0], color='skyblue')\n"
        "axes[0,0].set_title('Age Distribution')\n"
        "\n"
        "sns.histplot(df_raw['Annual Income'], kde=True, ax=axes[0,1], color='salmon')\n"
        "axes[0,1].set_title('Annual Income Distribution')\n"
        "\n"
        "sns.histplot(df_raw['Spending Score'], kde=True, ax=axes[1,0], color='lightgreen')\n"
        "axes[1,0].set_title('Spending Score Distribution')\n"
        "\n"
        "sns.histplot(df_raw['Purchase Frequency'], kde=True, ax=axes[1,1], color='violet')\n"
        "axes[1,1].set_title('Purchase Frequency Distribution')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))
    
    # Cell 5: Income vs Spending Scatter
    cells.append(nbf.v4.new_markdown_cell(
        "### Income vs Spending Score\n"
        "Let's visualize the raw relationship between Annual Income and Spending Score to see if there are visual clusters."
    ))
    cells.append(nbf.v4.new_code_cell(
        "plt.figure(figsize=(10, 6))\n"
        "sns.scatterplot(data=df_raw, x='Annual Income', y='Spending Score', hue='True Segment', palette='viridis', alpha=0.8)\n"
        "plt.title('Annual Income vs Spending Score (True Personas)')\n"
        "plt.xlabel('Annual Income ($)')\n"
        "plt.ylabel('Spending Score (1-100)')\n"
        "plt.show()"
    ))
    
    # Cell 6: Correlation heatmap
    cells.append(nbf.v4.new_markdown_cell(
        "### Correlation Analysis\n"
        "Let's plot the correlation matrix of numerical attributes."
    ))
    cells.append(nbf.v4.new_code_cell(
        "numeric_cols = df_raw.select_dtypes(include=[np.number]).columns\n"
        "plt.figure(figsize=(10, 8))\n"
        "sns.heatmap(df_raw[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)\n"
        "plt.title('Correlation Heatmap')\n"
        "plt.show()"
    ))
    
    # Cell 7: Preprocessing
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Preprocessing and Feature Engineering\n"
        "We'll scale the numerical features before running the clustering algorithms."
    ))
    cells.append(nbf.v4.new_code_cell(
        "# Select clustering features\n"
        "features = ['Age', 'Annual Income', 'Spending Score', 'Purchase Frequency', 'Average Order Value', 'Customer Loyalty Score']\n"
        "scaler = StandardScaler()\n"
        "X = scaler.fit_transform(df_raw[features])\n"
        "df_scaled = pd.DataFrame(X, columns=[f\"{f}_Scaled\" for f in features])\n"
        "df_scaled.head()"
    ))
    
    # Cell 8: K-Means Elbow & Silhouette
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Clustering Analysis\n"
        "### K-Means: Find Optimal Clusters (Elbow Method & Silhouette Scores)"
    ))
    cells.append(nbf.v4.new_code_cell(
        "inertia = []\n"
        "sil_scores = []\n"
        "k_range = range(2, 11)\n"
        "\n"
        "for k in k_range:\n"
        "    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)\n"
        "    labels = kmeans.fit_predict(X)\n"
        "    inertia.append(kmeans.inertia_)\n"
        "    sil_scores.append(silhouette_score(X, labels))\n"
        "\n"
        "# Plot metrics\n"
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))\n"
        "\n"
        "ax1.plot(k_range, inertia, 'bo-', color='teal', linewidth=2)\n"
        "ax1.set_title('Elbow Curve (Inertia vs. k)')\n"
        "ax1.set_xlabel('Number of Clusters (k)')\n"
        "ax1.set_ylabel('Inertia')\n"
        "\n"
        "ax2.plot(k_range, sil_scores, 'ro-', color='crimson', linewidth=2)\n"
        "ax2.set_title('Silhouette Scores vs. k')\n"
        "ax2.set_xlabel('Number of Clusters (k)')\n"
        "ax2.set_ylabel('Silhouette Score')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))
    
    # Cell 9: Fit Final K-Means
    cells.append(nbf.v4.new_markdown_cell(
        "### Fit Optimal K-Means Model\n"
        "Based on the analysis (where $k=5$ peaks in silhouette score and shows an elbow bend), we train K-Means with 5 clusters."
    ))
    cells.append(nbf.v4.new_code_cell(
        "kmeans_final = KMeans(n_clusters=5, random_state=42, n_init=10)\n"
        "df_raw['Cluster_KMeans'] = kmeans_final.fit_predict(X)\n"
        "print(f\"K-Means Silhouette Score: {silhouette_score(X, df_raw['Cluster_KMeans']):.4f}\")"
    ))
    
    # Cell 10: Hierarchical clustering dendrogram
    cells.append(nbf.v4.new_markdown_cell(
        "### Hierarchical Clustering\n"
        "We can also use Hierarchical Clustering (Agglomerative) and plot a dendrogram to visualize the hierarchical divisions."
    ))
    cells.append(nbf.v4.new_code_cell(
        "# Calculate linkage matrix\n"
        "linked = linkage(X, method='ward')\n"
        "\n"
        "plt.figure(figsize=(12, 8))\n"
        "dendrogram(linked, truncate_mode='lastp', p=30, leaf_rotation=45, leaf_font_size=10, show_contracted=True)\n"
        "plt.title('Hierarchical Clustering Dendrogram (Truncated to 30 nodes)')\n"
        "plt.xlabel('Customer cluster sizes')\n"
        "plt.ylabel('Distance')\n"
        "plt.show()"
    ))
    
    # Cell 11: Hierarchical Silhouette
    cells.append(nbf.v4.new_code_cell(
        "agg_clustering = AgglomerativeClustering(n_clusters=5)\n"
        "df_raw['Cluster_Hierarchical'] = agg_clustering.fit_predict(X)\n"
        "print(f\"Hierarchical Clustering Silhouette Score: {silhouette_score(X, df_raw['Cluster_Hierarchical']):.4f}\")"
    ))
    
    # Cell 12: DBSCAN
    cells.append(nbf.v4.new_markdown_cell(
        "### DBSCAN Clustering\n"
        "Let's see if DBSCAN can successfully identify the customer groups. DBSCAN is useful because it doesn't require pre-specifying the number of clusters and detects noise/outliers."
    ))
    cells.append(nbf.v4.new_code_cell(
        "dbscan = DBSCAN(eps=0.8, min_samples=8)\n"
        "df_raw['Cluster_DBSCAN'] = dbscan.fit_predict(X)\n"
        "n_db_clusters = len(set(df_raw['Cluster_DBSCAN'])) - (1 if -1 in df_raw['Cluster_DBSCAN'].values else 0)\n"
        "print(f\"DBSCAN found {n_db_clusters} clusters and {list(df_raw['Cluster_DBSCAN']).count(-1)} noise points.\")"
    ))
    
    # Cell 13: Cluster Characterization
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Customer Segment Profiling\n"
        "Let's analyze the average metrics of the K-Means clusters to characterize and name each group."
    ))
    cells.append(nbf.v4.new_code_cell(
        "cluster_profiles = df_raw.groupby('Cluster_KMeans')[features].mean()\n"
        "cluster_profiles['Count'] = df_raw.groupby('Cluster_KMeans').size()\n"
        "cluster_profiles"
    ))
    
    # Cell 14: Final Named Segments Visualized
    cells.append(nbf.v4.new_markdown_cell(
        "### Visualizing Final Named Segments\n"
        "We'll map the clusters to their business profiles and plot the result on Income vs Spending Score."
    ))
    cells.append(nbf.v4.new_code_cell(
        "# Load saved final mappings (which were profiled in modeling.py)\n"
        "import json\n"
        "try:\n"
        "    with open('../models/segment_mapping.json') as f:\n"
        "        mapping = {int(k): v for k, v in json.load(f).items()}\n"
        "except:\n"
        "    # Fallback definition\n"
        "    mapping = {0: 'Premium High-Rollers', 1: 'Sloppy Spenders', 2: 'Value Seekers', 3: 'Affluent Loyalists', 4: 'Frugal Savers'}\n"
        "\n"
        "df_raw['Segment'] = df_raw['Cluster_KMeans'].map(mapping)\n"
        "\n"
        "plt.figure(figsize=(12, 8))\n"
        "sns.scatterplot(data=df_raw, x='Annual Income', y='Spending Score', hue='Segment', palette='Set1', s=60, alpha=0.8)\n"
        "plt.title('Discovered Customer Segments: Annual Income vs Spending Score')\n"
        "plt.xlabel('Annual Income ($)')\n"
        "plt.ylabel('Spending Score (1-100)')\n"
        "plt.legend(title='Customer Segment')\n"
        "plt.show()"
    ))
    
    # Cell 15: Business Recommendations
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Business Insights & Recommendations\n"
        "\n"
        "Based on our segment profiles, we define targeted strategies for each group:\n"
        "\n"
        "1. **Premium High-Rollers**:\n"
        "   * *Characteristics*: High income, High spending score, High AOV, High Loyalty.\n"
        "   * *Strategy*: VIP programs, early access to new premium products, personal shopping assistants, and high-tier loyalty perks.\n"
        "\n"
        "2. **Affluent Loyalists**:\n"
        "   * *Characteristics*: High income, Moderate spending score, High AOV, High Loyalty, Moderate frequency.\n"
        "   * *Strategy*: Targeted premium bundles, cross-selling high-value categories, and customer service guarantees.\n"
        "\n"
        "3. **Sloppy Spenders**:\n"
        "   * *Characteristics*: Younger age, Low/Moderate income, High spending score, Low AOV, High frequency.\n"
        "   * *Strategy*: Flash sales, referral codes, social media-driven marketing, micro-influencer campaigns, and cheap add-ons at checkout.\n"
        "\n"
        "4. **Value Seekers**:\n"
        "   * *Characteristics*: Moderate income, Moderate spending score, Moderate AOV, Moderate Loyalty.\n"
        "   * *Strategy*: Standard marketing campaigns, buy-one-get-one deals, loyalty point promotions, and practical product bundles.\n"
        "\n"
        "5. **Frugal Savers**:\n"
        "   * *Characteristics*: Low income, Low spending score, Low AOV, Low Loyalty.\n"
        "   * *Strategy*: Deep discount clearances, email newsletters with coupons, and utility-oriented product advertisements."
    ))
    
    nb['cells'] = cells
    
    # Save notebook
    os.makedirs("notebooks", exist_ok=True)
    nb_path = os.path.join("notebooks", "customer_segmentation.ipynb")
    with open(nb_path, "w") as f:
        nbf.write(nb, f)
        
    print(f"Jupyter notebook successfully generated and saved to {nb_path}")

if __name__ == "__main__":
    create_notebook()
