import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

# -------------------------------------------------------------
# 1. STREAMLIT APP CONFIGURATION & STYLING INJECTION
# -------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation & Behavioral Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom color palette matching CSS
SEGMENT_COLORS = {
    "Premium High-Rollers": "#FF9900",  # Coral/Orange
    "Affluent Loyalists": "#A855F7",    # Royal Purple
    "Value Seekers": "#00D2FF",         # Bright Cyan
    "Sloppy Spenders": "#F43F5E",       # Vibrant Rose
    "Frugal Savers": "#10B981"          # Emerald Green
}

def load_css(css_file_path):
    with open(css_file_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Load CSS stylesheet
css_path = os.path.join("app", "styles.css")
if os.path.exists(css_path):
    load_css(css_path)
else:
    # Fallback to current directory path just in case
    load_css("styles.css")

# -------------------------------------------------------------
# 2. DATA & MODEL LOADERS
# -------------------------------------------------------------
@st.cache_data
def load_customer_data():
    df = pd.read_csv("data/cleaned_customers.csv")
    return df

@st.cache_data
def load_clustering_metrics():
    with open("data/clustering_metrics.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_model_comparison():
    with open("data/model_comparison.json", "r") as f:
        return json.load(f)

@st.cache_resource
def load_models():
    scaler = joblib.load("models/scaler.pkl")
    kmeans = joblib.load("models/kmeans_model.pkl")
    with open("models/segment_mapping.json", "r") as f:
        mapping = {int(k): v for k, v in json.load(f).items()}
    return scaler, kmeans, mapping

# Load resources
try:
    df = load_customer_data()
    metrics = load_clustering_metrics()
    comparison = load_model_comparison()
    scaler, kmeans, segment_mapping = load_models()
    resources_loaded = True
except Exception as e:
    st.error(f"Error loading project resources: {e}")
    st.info("Please verify that you have executed the data generator and modeling scripts first.")
    resources_loaded = False

if resources_loaded:
    # -------------------------------------------------------------
    # 3. SIDEBAR NAVIGATION & STATIC SEGMENT PROFILE REFERENCE
    # -------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-logo">'
            '<h2>📊 SegmentAnalytics</h2>'
            '<p style="color: #9CA3AF; font-size: 0.85rem; margin-top: -10px;">Behavioral Insights Dashboard</p>'
            '</div>', 
            unsafe_allow_html=True
        )
        
        st.subheader("Data Summary")
        st.markdown(f"**Total Customers**: `{len(df)}`")
        st.markdown(f"**Clustered Features**: `6` Dimensions")
        st.markdown(f"**Model Type**: `K-Means (k=5)`")
        
        st.divider()
        st.subheader("Segment Colors")
        for name, color in SEGMENT_COLORS.items():
            st.markdown(
                f'<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">'
                f'<div style="width: 15px; height: 15px; background-color: {color}; border-radius: 4px;"></div>'
                f'<span style="font-size: 0.9rem;">{name}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
            
        st.divider()
        st.markdown(
            '<p style="text-align: center; color: #6B7280; font-size: 0.8rem;">Antigravity BI Suite v1.0.0</p>',
            unsafe_allow_html=True
        )

    # Main Dashboard Page Title
    st.markdown('<h1 class="gradient-header">Customer Segmentation & Behavioral Analytics</h1>', unsafe_allow_html=True)
    
    # 4. DASHBOARD TABS
    tab_overview, tab_clustering, tab_deepdive, tab_predictor = st.tabs([
        "📈 Executive Overview & EDA", 
        "🔬 Advanced Clustering & Diagnostics", 
        "🎯 Segment Profiles & Action Plans", 
        "👤 Real-Time Customer Predictor"
    ])

    # -------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW & EDA
    # -------------------------------------------------------------
    with tab_overview:
        # Row of KPI Cards
        total_customers = len(df)
        avg_income = df["Annual Income"].mean()
        avg_spend = df["Spending Score"].mean()
        avg_loyalty = df["Customer Loyalty Score"].mean()
        total_clv = df["CLV"].sum()
        
        st.markdown(
            f'<div class="kpi-container">'
            f'  <div class="kpi-card kpi-blue">'
            f'    <div class="kpi-title">Total Customers</div>'
            f'    <div class="kpi-value">{total_customers:,}</div>'
            f'    <div class="kpi-subtitle">Active Database</div>'
            f'  </div>'
            f'  <div class="kpi-card kpi-purple">'
            f'    <div class="kpi-title">Average Annual Income</div>'
            f'    <div class="kpi-value">${avg_income:,.0f}</div>'
            f'    <div class="kpi-subtitle">Median: ${df["Annual Income"].median():,.0f}</div>'
            f'  </div>'
            f'  <div class="kpi-card kpi-pink">'
            f'    <div class="kpi-title">Avg Spending Score</div>'
            f'    <div class="kpi-value">{avg_spend:.1f} / 100</div>'
            f'    <div class="kpi-subtitle">Standard Deviation: {df["Spending Score"].std():.1f}</div>'
            f'  </div>'
            f'  <div class="kpi-card kpi-orange">'
            f'    <div class="kpi-title">Avg Loyalty Score</div>'
            f'    <div class="kpi-value">{avg_loyalty:.1f} / 10</div>'
            f'    <div class="kpi-subtitle">Scale 1 (Low) - 10 (High)</div>'
            f'  </div>'
            f'  <div class="kpi-card kpi-green">'
            f'    <div class="kpi-title">Total Lifetime Value</div>'
            f'    <div class="kpi-value">${total_clv:,.0f}</div>'
            f'    <div class="kpi-subtitle">Estimated CLV Potential</div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True
        )
        
        # Grid of Main Charts
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Annual Income vs Spending Score (Key Customer Segments)")
            
            # Interactive 2D Scatter Plot
            fig_scatter = px.scatter(
                df, 
                x="Annual Income", 
                y="Spending Score", 
                color="Segment Name",
                hover_data=["Age", "Customer Loyalty Score", "Purchase Frequency", "Average Order Value", "CLV"],
                color_discrete_map=SEGMENT_COLORS,
                labels={"Annual Income": "Annual Income ($)", "Spending Score": "Spending Score (1-100)"}
            )
            fig_scatter.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", showline=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", showline=False)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Segment Distribution")
            
            # Pie Chart of Segment Counts
            seg_counts = df["Segment Name"].value_counts().reset_index()
            seg_counts.columns = ["Segment", "Count"]
            
            fig_pie = px.pie(
                seg_counts, 
                values="Count", 
                names="Segment",
                color="Segment",
                color_discrete_map=SEGMENT_COLORS,
                hole=0.4
            )
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.05)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Row 2: Demographics and CLV distribution
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Occupation Distribution Across Segments")
            
            # Stacked Bar chart of Occupation
            occ_df = df.groupby(["Segment Name", "Occupation"]).size().reset_index(name="Count")
            fig_occ = px.bar(
                occ_df, 
                x="Occupation", 
                y="Count", 
                color="Segment Name",
                barmode="stack",
                color_discrete_map=SEGMENT_COLORS
            )
            fig_occ.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_occ, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col4:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("RFM (Recency, Frequency, Monetary) Customer Segments")
            
            # Bar Chart of RFM segmentations
            rfm_counts = df["RFM_Segment"].value_counts().reset_index()
            rfm_counts.columns = ["RFM Segment", "Count"]
            
            fig_rfm = px.bar(
                rfm_counts, 
                x="Count", 
                y="RFM Segment", 
                orientation="h",
                color="RFM Segment",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_rfm.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                showlegend=False,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_rfm, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------
    # TAB 2: ADVANCED CLUSTERING & DIAGNOSTICS
    # -------------------------------------------------------------
    with tab_clustering:
        st.markdown(
            "Unsupervised machine learning allows us to segment the customer database without manual bias. "
            "We evaluated K-Means, Agglomerative Hierarchical, and DBSCAN algorithms. K-Means with $k=5$ was selected "
            "as the optimal model based on mathematical validation."
        )
        
        col_curve1, col_curve2 = st.columns(2)
        
        with col_curve1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Elbow Method (Inertia vs. k)")
            k_vals = [m["k"] for m in metrics]
            inertias = [m["inertia"] for m in metrics]
            
            fig_elbow = go.Figure()
            fig_elbow.add_trace(go.Scatter(
                x=k_vals, y=inertias, mode="lines+markers",
                line=dict(color="#00D2FF", width=3),
                marker=dict(size=8, color="#FFFFFF", line=dict(color="#00D2FF", width=2))
            ))
            # Highlight k=5
            fig_elbow.add_trace(go.Scatter(
                x=[5], y=[inertias[k_vals.index(5)]], mode="markers",
                marker=dict(size=14, color="#FF9900", line=dict(color="#FFFFFF", width=2)),
                name="Optimal (k=5)"
            ))
            fig_elbow.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                showlegend=False,
                xaxis=dict(title="Number of Clusters (k)", gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(title="Inertia (Within-Cluster Sum of Squares)", gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_elbow, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_curve2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Silhouette Coefficient (Validation Score)")
            silhouettes = [m["silhouette_score"] for m in metrics]
            
            fig_sil = go.Figure()
            fig_sil.add_trace(go.Scatter(
                x=k_vals, y=silhouettes, mode="lines+markers",
                line=dict(color="#F43F5E", width=3),
                marker=dict(size=8, color="#FFFFFF", line=dict(color="#F43F5E", width=2))
            ))
            # Highlight k=5
            fig_sil.add_trace(go.Scatter(
                x=[5], y=[silhouettes[k_vals.index(5)]], mode="markers",
                marker=dict(size=14, color="#FF9900", line=dict(color="#FFFFFF", width=2)),
                name="Optimal (k=5)"
            ))
            fig_sil.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                showlegend=False,
                xaxis=dict(title="Number of Clusters (k)", gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(title="Silhouette Coefficient", gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_sil, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Model Comparison Table & Metrics
        col_tbl, col_pca = st.columns([2, 3])
        
        with col_tbl:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Clustering Algorithm Benchmarking")
            
            comp_data = {
                "Algorithm": ["K-Means (Optimal)", "Agglomerative Hierarchical", "DBSCAN (Density-based)"],
                "Clusters Found": [comparison["kmeans"]["n_clusters"], comparison["hierarchical"]["n_clusters"], comparison["dbscan"]["n_clusters"]],
                "Silhouette Score": [
                    f"{comparison['kmeans']['silhouette']:.4f}",
                    f"{comparison['hierarchical']['silhouette']:.4f}",
                    f"{comparison['dbscan']['silhouette']:.4f} (excluding noise)" if comparison['dbscan']['silhouette'] != -1.0 else "N/A"
                ],
                "Noise / Outliers detected": ["None (Forced)", "None (Forced)", f"{comparison['dbscan']['noise_points']} customers"]
            }
            comp_df = pd.DataFrame(comp_data)
            st.table(comp_df)
            
            st.markdown(
                "**Key Takeaways**:\n"
                "* **K-Means** and **Hierarchical** clustering models yielded identical, high-quality Silhouette scores (`0.4501`), demonstrating robust cluster bounds.\n"
                "* **DBSCAN** successfully identified the dense cores but classified `34` customers as noise/outliers (eps=0.8, min_samples=8), which serves as a great filter for abnormal customer profiles."
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_pca:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("PCA Dimensionality Reduction (PC1 vs PC2)")
            
            # Apply PCA to project 6D features down to 2D
            features_for_pca = [
                "Age_Scaled", "Annual Income_Scaled", "Spending Score_Scaled", 
                "Purchase Frequency_Scaled", "Average Order Value_Scaled", "Customer Loyalty Score_Scaled"
            ]
            pca = PCA(n_components=2)
            pca_transformed = pca.fit_transform(df[features_for_pca])
            df["PC1"] = pca_transformed[:, 0]
            df["PC2"] = pca_transformed[:, 1]
            
            fig_pca = px.scatter(
                df, x="PC1", y="PC2", color="Segment Name",
                color_discrete_map=SEGMENT_COLORS,
                hover_data=["Age", "Annual Income", "Spending Score"],
                labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2"}
            )
            fig_pca.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", showticklabels=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", showticklabels=False)
            )
            st.plotly_chart(fig_pca, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        # 3D Clustering scatter
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("3D Customer Space: Age vs Annual Income vs Spending Score")
        fig_3d = px.scatter_3d(
            df, 
            x="Age", 
            y="Annual Income", 
            z="Spending Score", 
            color="Segment Name",
            color_discrete_map=SEGMENT_COLORS,
            opacity=0.8,
            height=600
        )
        fig_3d.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#F0F2F6",
            scene=dict(
                xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
                zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)")
            )
        )
        st.plotly_chart(fig_3d, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------
    # TAB 3: SEGMENT DEEP-DIVE & BUSINESS STRATEGY
    # -------------------------------------------------------------
    with tab_deepdive:
        # Segment dropdown selector
        selected_seg = st.selectbox(
            "Select Customer Segment for Analysis:", 
            list(SEGMENT_COLORS.keys())
        )
        
        # Filter dataframe for selected segment
        seg_df = df[df["Segment Name"] == selected_seg]
        
        # Segment Header Tag
        tag_class = "seg-premium"
        if selected_seg == "Affluent Loyalists": tag_class = "seg-affluent"
        elif selected_seg == "Value Seekers": tag_class = "seg-value"
        elif selected_seg == "Sloppy Spenders": tag_class = "seg-sloppy"
        elif selected_seg == "Frugal Savers": tag_class = "seg-frugal"
        
        st.markdown(
            f'<div class="segment-header {tag_class}">'
            f'  🔍 Segment Focus: {selected_seg}'
            f'</div>',
            unsafe_allow_html=True
        )
        
        col_profile_details, col_category_breakdown = st.columns([1, 1])
        
        with col_profile_details:
            st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
            st.subheader("Segment Characteristics")
            
            # Calculate averages for segment
            cnt = len(seg_df)
            avg_age_s = seg_df["Age"].mean()
            avg_inc_s = seg_df["Annual Income"].mean()
            avg_spend_s = seg_df["Spending Score"].mean()
            avg_freq_s = seg_df["Purchase Frequency"].mean()
            avg_aov_s = seg_df["Average Order Value"].mean()
            avg_loyalty_s = seg_df["Customer Loyalty Score"].mean()
            avg_clv_s = seg_df["CLV"].mean()
            
            # Characteristics Grid
            st.markdown(
                f"**Customer count**: `{cnt}` ({cnt/len(df)*100:.1f}% of total base)\n"
                f"- **Average Age**: `{avg_age_s:.1f} years`\n"
                f"- **Average Annual Income**: `${avg_inc_s:,.2f}`\n"
                f"- **Spending Score**: `{avg_spend_s:.1f} / 100`\n"
                f"- **Purchase Frequency**: `{avg_freq_s:.1f} times/year`\n"
                f"- **Average Order Value (AOV)**: `${avg_aov_s:,.2f}`\n"
                f"- **Customer Loyalty Score**: `{avg_loyalty_s:.1f} / 10`\n"
                f"- **Estimated Customer Lifetime Value (CLV)**: `${avg_clv_s:,.2f}`"
            )
            
            # Segment Description
            st.divider()
            st.subheader("Behavioral Persona")
            
            if selected_seg == "Premium High-Rollers":
                desc = ("These are your most valuable customers. They have high incomes and show impulsive high-spending behavior "
                        "accompanied by very high AOV. They buy frequently, love premium features, and show strong brand loyalty.")
            elif selected_seg == "Affluent Loyalists":
                desc = ("High-income customers who are highly loyal but make purchases less frequently compared to High-Rollers. "
                        "They have very high AOV when they do shop, reflecting careful, high-value deliberate purchases. High retention rates.")
            elif selected_seg == "Sloppy Spenders":
                desc = ("Mainly younger demographics or students with limited income but extremely high shopping activity and spending scores. "
                        "They shop very frequently but buy low-cost items (low AOV). Brand switching is common as loyalty scores are low.")
            elif selected_seg == "Value Seekers":
                desc = ("The largest segment representing standard middle-class shoppers. They exhibit moderate incomes, moderate spend rates, "
                        "moderate AOV, and stable loyalty scores. They respond well to value propositions, sales, and point systems.")
            else: # Frugal Savers
                desc = ("Low-income customers who are extremely cost-conscious. They shop very infrequently, spend minimal amounts (lowest AOV), "
                        "and have low loyalty score. They only shop when absolutely necessary or during massive clearance events.")
                
            st.write(desc)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_category_breakdown:
            st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
            st.subheader("Preferred Product Categories")
            
            # Parse categories list
            cats_series = seg_df["Product Categories Purchased"].str.split(", ").explode()
            cats_counts = cats_series.value_counts().reset_index()
            cats_counts.columns = ["Category", "Count"]
            
            # Plot categories
            fig_cats = px.bar(
                cats_counts, 
                x="Count", 
                y="Category", 
                orientation="h",
                color="Category",
                color_discrete_sequence=px.colors.sequential.Amesh
            )
            fig_cats.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#F0F2F6",
                showlegend=False,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_cats, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Marketing Recommendations Row
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Marketing Strategy & Campaign Recommendations")
        
        if selected_seg == "Premium High-Rollers":
            channel = "Direct Private Outreach, VIP Portals, Premium App Notifications"
            discount = "Not Price-Sensitive. Do not offer mass coupons. Offer exclusive early-access perks instead."
            campaign = ("**VIP Red Carpet Campaign**\n"
                        "Provide personal concierges, invite them to private launch events, offer complimentary product engraving, "
                        "and fast-track all order shipments. Focus messaging on prestige, convenience, and superior design.")
        elif selected_seg == "Affluent Loyalists":
            channel = "Email newsletters, High-end catalogues, Retargeting premium banners"
            discount = "Moderately Price-Sensitive. Focus rewards on loyalty points multipliers or premium category gifts."
            campaign = ("**Category Expansion Campaign**\n"
                        "Since they buy premium items but infrequently, offer bundled packages that introduce them to secondary premium categories "
                        "(e.g. cross-selling high-end Home appliances if they bought Electronics). Focus messaging on quality and lifetime warranty.")
        elif selected_seg == "Sloppy Spenders":
            channel = "TikTok, Instagram, Snapchat, Mobile Push notifications, Influencer Partnerships"
            discount = "Highly Price-Sensitive. High response rate to flash sales, 'Buy 1 Get 1 Free', and social referral discounts."
            campaign = ("**Social Loop Campaign**\n"
                        "Launch limited-time, trend-focused flash sales. Implement a gamified referral system where sharing with a friend "
                        "gives both users a $10 discount code. Highlight fast-fashion, instant trends, and beauty collections.")
        elif selected_seg == "Value Seekers":
            channel = "Email campaigns, Facebook, Google Search, Retargeting banners"
            discount = "Responsive to standard percentage discounts (e.g. 15% off) and free shipping thresholds."
            campaign = ("**Family Smart-Bundle Campaign**\n"
                        "Promote practical household bundles, subscription discounts (e.g., save 10% by auto-ordering monthly), "
                        "and tier-based reward structures (spend $100 and get a $20 gift card). Focus messaging on savings, reliability, and value.")
        else: # Frugal Savers
            channel = "SMS marketing, clearance email updates, printed mail circulars"
            discount = "Extremely Price-Sensitive. Only buys on clearance or steep promotions (> 50% off)."
            campaign = ("**Seasonal Clearance Extravaganza**\n"
                        "Send highly transparent price-drop alerts and clearance invitations. Highlight terms like 'Lowest Price of the Season' "
                        "and 'Guaranteed Savings'. Focus messaging purely on price cuts and utility.")
            
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown(f"**Preferred Marketing Channels**: `{channel}`")
            st.markdown(f"**Discount Sensitivity**: `{discount}`")
        with col_m2:
            st.markdown(
                f'<div class="campaign-box">'
                f'  {campaign}'
                f'</div>',
                unsafe_allow_html=True
            )
            
        st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------
    # TAB 4: REAL-TIME CUSTOMER CLASSIFIER & PREDICTOR
    # -------------------------------------------------------------
    with tab_predictor:
        st.markdown(
            "Use this interactive module to classify a new or prospective customer into one of our five mathematical segments "
            "based on their purchasing metrics and demographics. This allows your sales or support teams to instantly serve "
            "customized pitches or tailored discount structures."
        )
        
        col_form, col_pred_result = st.columns([2, 3])
        
        with col_form:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Enter Customer Details")
            
            with st.form("prediction_form"):
                # Input controls for the 6 clustering features
                age_input = st.slider("Age", 18, 80, 35, step=1)
                income_input = st.number_input("Annual Income ($)", min_value=5000, max_value=500000, value=65000, step=5000)
                spending_input = st.slider("Spending Score (1-100)", 1, 100, 50, step=1)
                frequency_input = st.slider("Purchase Frequency (Purchases/Year)", 1, 80, 20, step=1)
                aov_input = st.number_input("Average Order Value (AOV - $)", min_value=5.0, max_value=2000.0, value=85.0, step=5.0)
                loyalty_input = st.slider("Customer Loyalty Score (1-10)", 1, 10, 6, step=1)
                
                # Form submit button
                submit_btn = st.form_submit_button("Classify Customer", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_pred_result:
            if submit_btn:
                # 1. Scaling the numerical input features
                # Order of features used to fit the scaler: Age, Annual Income, Spending Score, Purchase Frequency, Average Order Value, Customer Loyalty Score
                raw_inputs = np.array([[
                    age_input,
                    income_input,
                    spending_input,
                    frequency_input,
                    aov_input,
                    loyalty_input
                ]])
                
                scaled_inputs = scaler.transform(raw_inputs)
                
                # 2. Predict cluster
                predicted_cluster = int(kmeans.predict(scaled_inputs)[0])
                predicted_segment = segment_mapping[predicted_cluster]
                
                # 3. Compute derived features (CLV and RFM estimation)
                derived_monetary = aov_input * frequency_input
                derived_lifespan = loyalty_input * 0.8 + 1.0
                derived_clv = derived_monetary * derived_lifespan
                
                # Determine styling tag
                tag_class = "seg-premium"
                card_grad = "linear-gradient(135deg, rgba(255, 153, 0, 0.2) 0%, rgba(20, 24, 33, 0.8) 100%)"
                border_col = "#FF9900"
                if predicted_segment == "Affluent Loyalists":
                    tag_class = "seg-affluent"
                    card_grad = "linear-gradient(135deg, rgba(127, 0, 255, 0.2) 0%, rgba(20, 24, 33, 0.8) 100%)"
                    border_col = "#A855F7"
                elif predicted_segment == "Value Seekers":
                    tag_class = "seg-value"
                    card_grad = "linear-gradient(135deg, rgba(0, 210, 255, 0.2) 0%, rgba(20, 24, 33, 0.8) 100%)"
                    border_col = "#00D2FF"
                elif predicted_segment == "Sloppy Spenders":
                    tag_class = "seg-sloppy"
                    card_grad = "linear-gradient(135deg, rgba(255, 0, 127, 0.2) 0%, rgba(20, 24, 33, 0.8) 100%)"
                    border_col = "#F43F5E"
                elif predicted_segment == "Frugal Savers":
                    tag_class = "seg-frugal"
                    card_grad = "linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(20, 24, 33, 0.8) 100%)"
                    border_col = "#10B981"
                
                # Dynamic recommendations
                if predicted_segment == "Premium High-Rollers":
                    sales_msg = "Offer luxury VIP program access, free same-day shipping, and premium brand catalogs. Do not offer discount codes."
                elif predicted_segment == "Affluent Loyalists":
                    sales_msg = "Recommend premium bundles, extended product warranties, and high-value accessories. Highlight reliability."
                elif predicted_segment == "Sloppy Spenders":
                    sales_msg = "Serve a pop-up with a 24-hour flash sale or a social sharing coupon (e.g. 'Share to get 20% off'). Recommend trend items."
                elif predicted_segment == "Value Seekers":
                    sales_msg = "Recommend standard bundle packs, reward point promotions, or free shipping on orders over $75."
                else:
                    sales_msg = "Promote seasonal clearance items, basic essentials, and utility-focused options. Focus communication on savings."
                
                # Render prediction result card
                st.markdown(
                    f'<div class="prediction-box" style="background: {card_grad}; border: 1px solid {border_col}; box-shadow: 0 8px 30px {border_col}2A;">'
                    f'  <h3 style="margin-top: 0; font-size: 1.1rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em;">Classification Result</h3>'
                    f'  <div style="font-size: 2.2rem; font-weight: 800; color: #FFFFFF; margin-bottom: 15px;">{predicted_segment}</div>'
                    f'  <div class="segment-header {tag_class}">Cluster ID: {predicted_cluster}</div>'
                    f'  <hr style="border-color: rgba(255,255,255,0.08); margin: 20px 0;">'
                    f'  <h4 style="color: #F3F4F6; margin-bottom: 5px;">Estimated Customer Lifetime Value</h4>'
                    f'  <div style="font-size: 1.8rem; font-weight: 700; color: #10B981; margin-bottom: 20px;">${derived_clv:,.2f}</div>'
                    f'  <h4 style="color: #F3F4F6; margin-bottom: 5px;">Immediate Marketing Action Plan</h4>'
                    f'  <p style="color: #D1D5DB; font-size: 1rem; line-height: 1.5;">{sales_msg}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                # Idle state instruction
                st.markdown(
                    '<div class="glass-card" style="text-align: center; padding: 50px 20px; color: #9CA3AF;">'
                    '  <span style="font-size: 3rem;">👤</span>'
                    '  <h3>Waiting for Input</h3>'
                    '  <p>Fill out the customer metrics form on the left and click "Classify Customer" to run the classification model.</p>'
                    '</div>',
                    unsafe_allow_html=True
                )
else:
    st.warning("Please run the backend models to unlock dashboard features.")
