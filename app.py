import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Marketing Campaign Performance Predictor",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 1. LOAD SAVED MODELS, FEATURES & THRESHOLD
# ==========================================
@st.cache_resource
def load_artifacts():
    reg_model = joblib.load("best_revenue_regressor.pkl")
    reg_features = joblib.load("reg_model_features.pkl")
    clf_model = joblib.load("best_profit_classifier.pkl")
    clf_features = joblib.load("clf_model_features.pkl")
    try:
        clf_threshold = float(joblib.load("clf_threshold.pkl"))
    except FileNotFoundError:
        clf_threshold = 0.50
    return reg_model, reg_features, clf_model, clf_features, clf_threshold

try:
    reg_model, reg_features, clf_model, clf_features, clf_threshold = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing model file: {e}. Place all .pkl files in the same folder as app.py.")
    st.stop()

# ==========================================
# 2. APP HEADER
# ==========================================
st.title("📊 Marketing Campaign Performance Predictor")
st.markdown(
    "Interactive ML deployment for predicting **Expected Revenue** (Polynomial Linear Regression) "
    "and **Campaign Profitability** (Leakage-Free Classification)."
)

# ==========================================
# 3. SEPARATE TABS FOR REGRESSION & CLASSIFICATION
# ==========================================
tab_reg, tab_clf = st.tabs([
    "📈 Revenue Prediction (Polynomial Regression)",
    "🎯 Profit / Loss Prediction (Leakage-Free Classification)"
])

# ==============================================================================
# TAB 1: REGRESSION MODEL (REVENUE PREDICTION)
# ==============================================================================
with tab_reg:
    st.subheader("Predict Expected Campaign Revenue")
    st.caption("Powered by Polynomial Linear Regression (Degree 2 + Ridge) — includes Target ROI & Total Spend.")

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        r_campaign_type = st.selectbox("Campaign Type", ["Paid Ads", "Social Media", "Influencer", "SEO", "Email"], key="r_type")
        r_impressions = st.number_input("Impressions", min_value=100, value=50000, step=1000, key="r_imp")
        r_clicks = st.number_input("Clicks", min_value=1, value=2500, step=100, key="r_clicks")

    with col_in2:
        r_leads = st.number_input("Leads", min_value=1, value=600, step=50, key="r_leads")
        r_conversions = st.number_input("Conversions", min_value=1, value=150, step=10, key="r_conv")
        r_acq_cost = st.number_input("Acquisition Cost (₹ per conversion)", min_value=1.0, value=120.0, step=5.0, key="r_cost")

    with col_in3:
        r_eng_score = st.slider("Engagement Score (0 - 10)", min_value=0.0, max_value=10.0, value=6.8, step=0.1, key="r_eng")
        r_roi = st.number_input("Target / Expected ROI", value=1.5, step=0.1, key="r_roi")

    # Preprocessing & Feature Engineering for Regression
    r_total_spend = round(r_acq_cost * r_conversions, 2)
    r_ctr = r_clicks / r_impressions if r_impressions > 0 else 0.0
    r_lead_conv = r_leads / r_clicks if r_clicks > 0 else 0.0
    r_sales_conv = r_conversions / r_leads if r_leads > 0 else 0.0
    r_eng_per_cost = r_eng_score / r_acq_cost if r_acq_cost > 0 else 0.0
    r_spend_x_roi = r_total_spend * r_roi

    reg_dict = {
        "impressions": r_impressions,
        "clicks": r_clicks,
        "leads": r_leads,
        "conversions": r_conversions,
        "acquisition_cost": r_acq_cost,
        "engagement_score": r_eng_score,
        "roi": r_roi,
        "total_spend": r_total_spend,
        "spend_x_roi": r_spend_x_roi,
        "ctr": r_ctr,
        "lead_conversion_rate": r_lead_conv,
        "sales_conversion_rate": r_sales_conv,
        "engagement_per_cost": r_eng_per_cost,
        f"campaign_type_{r_campaign_type}": 1,
    }

    X_reg_input = pd.DataFrame([{col: reg_dict.get(col, 0) for col in reg_features}])
    pred_revenue = float(reg_model.predict(X_reg_input)[0])
    pred_net_profit = pred_revenue - r_total_spend

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Revenue", f"₹ {pred_revenue:,.2f}")
    m2.metric("Total Campaign Spend", f"₹ {r_total_spend:,.2f}")
    m3.metric("Projected Net Profit", f"₹ {pred_net_profit:,.2f}", delta=f"ROI: {r_roi:.2f}x")

    chart_l, chart_r = st.columns(2)
    with chart_l:
        fin_df = pd.DataFrame({
            "Metric": ["Total Spend", "Predicted Revenue", "Projected Net Profit"],
            "Amount (₹)": [r_total_spend, pred_revenue, pred_net_profit]
        })
        fig_fin = px.bar(
            fin_df, x="Metric", y="Amount (₹)",
            title=f"{r_campaign_type} — Spend vs. Predicted Revenue & Net Profit",
            color="Metric", text_auto=".2s",
            color_discrete_sequence=["#EF553B", "#00CC96", "#636EFA"]
        )
        fig_fin.update_layout(showlegend=False)
        st.plotly_chart(fig_fin, use_container_width=True)

    with chart_r:
        funnel_df = pd.DataFrame({
            "Stage": ["Impressions", "Clicks", "Leads", "Conversions"],
            "Count": [r_impressions, r_clicks, r_leads, r_conversions]
        })
        fig_funnel = px.funnel(
            funnel_df, x="Count", y="Stage",
            title="Campaign Conversion Funnel",
            color="Stage",
            color_discrete_sequence=["#636EFA", "#00CC96", "#AB63FA", "#FFA15A"]
        )
        st.plotly_chart(fig_funnel, use_container_width=True)


# ==============================================================================
# TAB 2: CLASSIFICATION MODEL (PROFIT VS LOSS — STRICTLY LEAKAGE-FREE)
# ==============================================================================
with tab_clf:
    st.subheader("Predict Campaign Outcome (Profit vs. Loss)")
    st.caption(
        "Powered by HistGradientBoostingClassifier — strictly excludes ROI, Revenue, Net Profit, "
        "and Total Spend to prevent data leakage."
    )

    c_col1, c_col2, c_col3 = st.columns(3)
    with c_col1:
        c_campaign_type = st.selectbox("Campaign Type", ["Paid Ads", "Social Media", "Influencer", "SEO", "Email"], key="c_type")
        c_segment = st.selectbox("Customer Segment", ["Youth", "Working Women", "Premium Shoppers", "Tier 2 City Customers"], key="c_seg")
        c_channels = st.multiselect(
            "Channels Used (Multi-Label)",
            ["Instagram", "Facebook", "Google", "YouTube", "Email", "WhatsApp"],
            default=["Instagram", "Google"],
            key="c_channels"
        )

    with c_col2:
        c_impressions = st.number_input("Impressions", min_value=100, value=50000, step=1000, key="c_imp")
        c_clicks = st.number_input("Clicks", min_value=1, value=2500, step=100, key="c_clicks")
        c_leads = st.number_input("Leads", min_value=1, value=600, step=50, key="c_leads")

    with c_col3:
        c_conversions = st.number_input("Conversions", min_value=1, value=150, step=10, key="c_conv")
        c_acq_cost = st.number_input("Acquisition Cost (₹ per conversion)", min_value=1.0, value=120.0, step=5.0, key="c_cost")
        c_eng_score = st.slider("Engagement Score (0 - 10)", min_value=0.0, max_value=10.0, value=6.8, step=0.1, key="c_eng")

    # Preprocessing & Feature Engineering for Classification (Zero Leakage)
    c_ctr = c_clicks / c_impressions if c_impressions > 0 else 0.0
    c_lead_conv = c_leads / c_clicks if c_clicks > 0 else 0.0
    c_sales_conv = c_conversions / c_leads if c_leads > 0 else 0.0
    c_overall_conv = c_conversions / c_impressions if c_impressions > 0 else 0.0
    c_spend_proxy = c_acq_cost * c_conversions
    c_cost_per_lead = c_spend_proxy / c_leads if c_leads > 0 else 0.0
    c_cost_per_click = c_spend_proxy / c_clicks if c_clicks > 0 else 0.0
    c_cpm_proxy = (c_spend_proxy * 1000) / c_impressions if c_impressions > 0 else 0.0
    c_eng_per_cost = c_eng_score / c_acq_cost if c_acq_cost > 0 else 0.0
    c_conv_x_eng = c_conversions * c_eng_score
    c_eng_x_sales = c_eng_score * c_sales_conv

    clf_dict = {
        "impressions": c_impressions,
        "clicks": c_clicks,
        "leads": c_leads,
        "conversions": c_conversions,
        "acquisition_cost": c_acq_cost,
        "engagement_score": c_eng_score,
        "ctr": c_ctr,
        "lead_conversion_rate": c_lead_conv,
        "sales_conversion_rate": c_sales_conv,
        "overall_conv_rate": c_overall_conv,
        "cost_per_lead": c_cost_per_lead,
        "cost_per_click": c_cost_per_click,
        "cpm_proxy": c_cpm_proxy,
        "engagement_per_cost": c_eng_per_cost,
        "conv_x_engagement": c_conv_x_eng,
        "eng_x_sales_rate": c_eng_x_sales,
        f"campaign_type_{c_campaign_type}": 1,
        f"customer_segment_{c_segment}": 1,
    }

    for ch in c_channels:
        clf_dict[f"channel_{ch.lower().replace(' ', '_')}"] = 1

    X_clf_input = pd.DataFrame([{col: clf_dict.get(col, 0) for col in clf_features}])
    pred_proba = float(clf_model.predict_proba(X_clf_input)[0][1])
    pred_profit_flag = int(pred_proba >= clf_threshold)

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        if pred_profit_flag == 1:
            st.success("### ✅ PROFITABLE CAMPAIGN")
            st.metric("Profit Probability", f"{pred_proba*100:.2f}%", delta=f"+{(pred_proba - clf_threshold)*100:.1f}% above threshold")
        else:
            st.error("### ❌ LOSS-MAKING CAMPAIGN")
            st.metric("Profit Probability", f"{pred_proba*100:.2f}%", delta=f"{(pred_proba - clf_threshold)*100:.1f}% below threshold", delta_color="inverse")

        st.info(
            f"**Engineered Funnel Rates:**\n"
            f"- **CTR:** {c_ctr*100:.2f}%\n"
            f"- **Lead Conv. Rate:** {c_lead_conv*100:.2f}%\n"
            f"- **Sales Conv. Rate:** {c_sales_conv*100:.2f}%\n"
            f"- **Engagement / Cost:** {c_eng_per_cost:.4f}"
        )

    with res_col2:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred_proba * 100,
            title={"text": f"Profitability Confidence (%) — Decision Threshold: {clf_threshold*100:.0f}%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00CC96" if pred_profit_flag == 1 else "#EF553B"},
                "steps": [
                    {"range": [0, clf_threshold * 100], "color": "#fdecea"},
                    {"range": [clf_threshold * 100, 100], "color": "#e8f8f5"}
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": clf_threshold * 100}
            }
        ))
        fig_gauge.update_layout(height=340)
        st.plotly_chart(fig_gauge, use_container_width=True)