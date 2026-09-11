import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Nykaa Marketing Campaign Predictor",
    page_icon="📈",
    layout="wide"
)

# 1. Load Saved Models & Feature Columns
@st.cache_resource
def load_artifacts():
    clf = joblib.load('classifier_model.pkl')
    reg = joblib.load('regressor_model.pkl')
    feature_cols = joblib.load('feature_columns.pkl')
    return clf, reg, feature_cols

try:
    clf, reg, feature_cols = load_artifacts()
except Exception as e:
    st.error("Model files not found. Run 'train_and_save_models.py' first.")
    st.stop()

# Title and Header
st.title("📈 Nykaa Marketing Campaign Predictor")
st.markdown("Predict campaign **Revenue** and **Profitability (Profit/Loss)** using machine learning models without data leakage.")

# 2. Sidebar - Interactive User Inputs
st.sidebar.header("🎯 Campaign Input Parameters")

# Categorical Inputs
campaign_type = st.sidebar.selectbox(
    "Campaign Type",
    ["Social Media", "Paid Ads", "Influencer", "Email", "SEO"]
)

customer_segment = st.sidebar.selectbox(
    "Customer Segment",
    ["Working Women", "College Students", "Tier 2 City Customers", "Premium Shoppers", "Youth"]
)

target_audience = st.sidebar.selectbox(
    "Target Audience",
    ["Women 18-35", "Beauty Enthusiasts", "Gen Z", "Working Professionals"]
)

language = st.sidebar.selectbox(
    "Language",
    ["English", "Hindi", "Tamil", "Telugu", "Bengali"]
)

# Channel Checkbox Inputs
st.sidebar.subheader("Distribution Channels")
ch_email = st.sidebar.checkbox("Email", value=True)
ch_fb = st.sidebar.checkbox("Facebook", value=True)
ch_google = st.sidebar.checkbox("Google", value=True)
ch_insta = st.sidebar.checkbox("Instagram", value=True)
ch_whatsapp = st.sidebar.checkbox("WhatsApp", value=False)
ch_youtube = st.sidebar.checkbox("YouTube", value=False)

# Numerical Telemetry Inputs
st.sidebar.subheader("Engagement & Funnel Metrics")
duration = st.sidebar.slider("Campaign Duration (Days)", min_value=1, max_value=60, value=15)
impressions = st.sidebar.number_input("Impressions", min_value=100, max_value=1000000, value=50000, step=1000)
clicks = st.sidebar.number_input("Clicks", min_value=10, max_value=100000, value=2500, step=100)
leads = st.sidebar.number_input("Leads", min_value=1, max_value=20000, value=500, step=50)
conversions = st.sidebar.number_input("Conversions", min_value=1, max_value=5000, value=120, step=10)
engagement_score = st.sidebar.slider("Engagement Score (1-20)", min_value=1.0, max_value=20.0, value=12.5, step=0.1)

# 3. Preprocessing & Feature Engineering Step
def prepare_input_features():
    raw_data = pd.DataFrame([{
        'Duration': duration,
        'Impressions': impressions,
        'Clicks': clicks,
        'Leads': leads,
        'Conversions': conversions,
        'Engagement_Score': engagement_score,
        'Campaign_Type': campaign_type,
        'Customer_Segment': customer_segment,
        'Target_Audience': target_audience,
        'Language': language,
        'Channel_Email': int(ch_email),
        'Channel_Facebook': int(ch_fb),
        'Channel_Google': int(ch_google),
        'Channel_Instagram': int(ch_insta),
        'Channel_Unknown': 0,
        'Channel_WhatsApp': int(ch_whatsapp),
        'Channel_YouTube': int(ch_youtube),
        'CTR': clicks / (impressions + 1),
        'Conversion_Rate': conversions / (clicks + 1),
        'Lead_Conversion_Ratio': conversions / (leads + 1),
        'Engagement_Per_Click': engagement_score / (clicks + 1)
    }])
    
    # One-hot encode and align columns to match trained model
    encoded = pd.get_dummies(raw_data)
    aligned_df = pd.DataFrame(0, index=[0], columns=feature_cols)
    for col in encoded.columns:
        if col in aligned_df.columns:
            aligned_df[col] = encoded[col]
            
    return aligned_df

input_df = prepare_input_features()

# 4. Predict & Display Results
pred_revenue = reg.predict(input_df)[0]
pred_profit_class = clf.predict(input_df)[0]
pred_profit_prob = clf.predict_proba(input_df)[0][1]

st.markdown("---")
st.subheader("🚀 Model Predictions")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Predicted Revenue",
        value=f"₹{pred_revenue:,.2f}"
    )

with col2:
    if pred_profit_class == 1:
        st.success("Status: **PROFITABLE** 🎉")
    else:
        st.error("Status: **LOSS** ⚠️")

with col3:
    st.metric(
        label="Profitability Probability",
        value=f"{pred_profit_prob * 100:.1f}%"
    )

# 5. Visualizations
st.markdown("---")
st.subheader("📊 Campaign Metrics & Funnel Visualization")

vis_col1, vis_col2 = st.columns(2)

with vis_col1:
    # Campaign Funnel Chart
    funnel_fig = go.Figure(go.Funnel(
        y=['Impressions', 'Clicks', 'Leads', 'Conversions'],
        x=[impressions, clicks, leads, conversions],
        textinfo="value+percent initial",
        marker={"color": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]}
    ))
    funnel_fig.update_layout(title_text="Campaign Performance Funnel")
    st.plotly_chart(funnel_fig, use_container_width=True)

with vis_col2:
    # Key Interaction Ratios Bar Chart
    ctr = (clicks / (impressions + 1)) * 100
    cvr = (conversions / (clicks + 1)) * 100
    lead_cvr = (conversions / (leads + 1)) * 100
    
    ratios_df = pd.DataFrame({
        'Metric': ['CTR (%)', 'Conversion Rate (%)', 'Lead Conversion Ratio (%)'],
        'Value': [ctr, cvr, lead_cvr]
    })
    
    ratio_fig = px.bar(
        ratios_df, x='Metric', y='Value', 
        title="Derived Interaction Ratios",
        text_auto='.2f', color='Metric'
    )
    st.plotly_chart(ratio_fig, use_container_width=True)