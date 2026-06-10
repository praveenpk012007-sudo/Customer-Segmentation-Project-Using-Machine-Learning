# Customer Segmentation and Behavioral Analytics Dashboard

An end-to-end Machine Learning customer analytics platform. This system groups customers based on purchasing behavior, demographics, and loyalty metrics using unsupervised clustering algorithms, and visualizes them on a premium dark-themed Streamlit dashboard.

---

## 📊 Features

* **Data Preprocessing Pipeline**: Handles data normalization, category encoding, and cleans duplicate rows.
* **RFM (Recency, Frequency, Monetary) Segmentation**: Classifies users into standard behavioral cells (e.g. Champions, Loyal, Churning, At Risk).
* **Customer Lifetime Value (CLV)**: Computes lifetime monetary value metrics derived from loyalty scores and annual spend.
* **Unsupervised Clustering Engine**: Performs K-Means, Agglomerative Hierarchical, and DBSCAN clustering, finding the optimal $k=5$ customer segments.
* **Jupyter Notebook**: Interactive notebook for step-by-step Exploratory Data Analysis (EDA) and model validation.
* **Premium Dashboard UI**: Multi-tab dashboard built with Streamlit and styled with custom glassmorphism CSS, featuring interactive Plotly 2D/3D visualizations and a real-time segment predictor for new customers.

---

## 📁 Project Directory Structure

```
Customer Segmentation Project Using Machine Learning/
├── .streamlit/
│   └── config.toml                  # Streamlit theme colors config
├── app/
│   ├── main.py                      # Dashboard application logic
│   └── styles.css                   # Custom CSS styling (glassmorphism cards)
├── data/
│   ├── raw_customers.csv            # Generated raw customer data
│   ├── cleaned_customers.csv        # Cleaned dataset with segment labels
│   ├── clustering_metrics.json      # Inertia & Silhouette scores for Elbow curves
│   └── model_comparison.json        # Silhouette scores of different models
├── models/
│   ├── kmeans_model.pkl             # Trained K-Means model
│   ├── scaler.pkl                   # Trained StandardScaler for scaling inputs
│   ├── encoders.pkl                 # Encoders for categorical features
│   └── segment_mapping.json         # Cluster ID to Segment name mapping
├── notebooks/
│   └── customer_segmentation.ipynb  # Documented Jupyter Notebook for EDA & ML
├── src/
│   ├── data_generator.py            # Generates realistic synthetic customer dataset
│   ├── preprocess.py                # Preprocesses features, runs RFM & CLV
│   ├── modeling.py                  # Trains clustering models and profiles segments
│   └── create_notebook.py           # Helper script to programmatically create notebooks
├── requirements.txt                 # Project library dependencies
└── README.md                        # Project documentation
```

---

## 🚀 Setup & Execution Instructions

Ensure you have **Python 3.12+** installed on your system.

### 1. Initialize Virtual Environment & Install Dependencies

Open a terminal (PowerShell or CMD) in the project workspace root and run:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Windows CMD:
.venv\Scripts\activate.bat

# Install required packages
pip install -r requirements.txt
```

### 2. Run the Data & Modeling Pipeline

Execute the scripts to generate the synthetic database, pre-process attributes, train models, and output serialized assets:

```bash
# Generate raw customer dataset
python src/data_generator.py

# Clean data, engineer RFM & CLV features, scale inputs
python src/preprocess.py

# Train models, calculate diagnostics, and profile segments
python src/modeling.py

# Programmatically generate the Jupyter Notebook
python src/create_notebook.py
```

### 3. Launch the Interactive Dashboard

With the virtual environment active, run the Streamlit server:

```bash
streamlit run app/main.py
```

The application will start hosting locally and open in your default browser at `http://localhost:8501`.

---

## 🔬 Modeling Outcomes

* **Optimal Number of Clusters**: Selected $k=5$ based on Silhouette score optimization (`0.4501`) and the Elbow curvature.
* **Customer Personas Discovered**:
  1. **Premium High-Rollers**: Highest income, high spending, highest loyalty, frequent premium buyers.
  2. **Affluent Loyalists**: High income, moderate spending, high loyalty, low frequency (large ticket buys).
  3. **Value Seekers**: Moderate income, moderate spending, moderate loyalty, practical standard shoppers.
  4. **Sloppy Spenders**: Low/Moderate income, high spending, low loyalty, younger active buyers.
  5. **Frugal Savers**: Low income, low spending, low loyalty, price-sensitive deal seekers.
