import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Set page config for a professional look
st.set_page_config(page_title="Demand Intelligence Platform", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    [data-testid="stSidebar"] { background-color: #001f3f; color: white; }
    .stBadge { background-color: #28a745; color: white; padding: 5px 10px; border-radius: 15px; }
    </style>
""", unsafe_allow_html=True)

def load_mock_data():
    dates = pd.date_range(start="2024-01-01", periods=100)
    actuals = np.random.normal(50, 10, 100).cumsum() / 10 + 20
    forecast = actuals[-1] + np.random.normal(0, 5, 28).cumsum() / 5
    return dates, actuals, forecast

def demand_forecast_page():
    st.title("📈 Demand Forecasting")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader("Controls")
        st.selectbox("Select Store", ["STORE_01 (Hypermarket)", "STORE_02 (Supermarket)"])
        st.selectbox("Select Product", ["PROD_001 (Beverages)", "PROD_042 (Frozen Foods)"])
        st.slider("Forecast Horizon (Days)", 7, 90, 28)
        st.checkbox("Show 95% Confidence Interval", value=True)
        st.checkbox("Show 80% Confidence Interval", value=True)
        
    with col2:
        dates, actuals, forecast = load_mock_data()
        future_dates = pd.date_range(dates[-1] + timedelta(days=1), periods=28)
        
        fig = go.Figure()
        # Actuals
        fig.add_trace(go.Scatter(x=dates, y=actuals, mode='lines', name='Historical Sales', line=dict(color='#001f3f')))
        # Forecast
        fig.add_trace(go.Scatter(x=future_dates, y=forecast, mode='lines+markers', name='Point Forecast', line=dict(color='#28a745', dash='dash')))
        
        # Shaded Intervals (Mocked)
        fig.add_trace(go.Scatter(
            x=future_dates.tolist() + future_dates.tolist()[::-1],
            y=(forecast + 5).tolist() + (forecast - 5).tolist()[::-1],
            fill='toself', fillcolor='rgba(40, 167, 69, 0.2)', line=dict(color='rgba(255,255,255,0)'), name='95% Interval'
        ))
        
        fig.update_layout(title="Sales Forecast with Uncertainty Quantification", plot_bgcolor='white', hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)
        
    c1, c2, c3 = st.columns(3)
    c1.metric("Model WAPE", "8.4%", "-1.2%")
    c2.metric("Bias (Mean Error)", "+0.42", "Within Tolerance")
    c3.metric("Service Level Impact", "+3.1%", "Green")

def model_comparison_page():
    st.title("📊 Model Performance Review")
    df_metrics = pd.DataFrame({
        "Model": ["TFT (Deep Learning)", "LightGBM Global", "Prophet", "SARIMA", "Naive"],
        "WAPE": ["7.2%", "8.5%", "11.2%", "14.5%", "18.1%"],
        "MASE": [0.82, 0.88, 1.05, 1.15, 1.00],
        "sMAPE": ["6.8%", "7.9%", "10.1%", "12.4%", "15.2%"],
        "Coverage (95%)": ["94.2%", "88.1%", "91.5%", "85.2%", "N/A"]
    })
    st.table(df_metrics.style.set_properties(**{'background-color': '#ffffff', 'color': '#001f3f'}))

def inventory_intelligence_page():
    st.title("📦 Inventory Optimization")
    st.info("Recommendations based on 95% service level targets and lead-time uncertainty.")
    
    inv_data = pd.DataFrame({
        "Product": ["Soft Drink A", "Frozen Pizza B", "Milk 1L", "Chips Large"],
        "Stock": [150, 45, 12, 300],
        "ROP": [120, 80, 50, 100],
        "Safety Stock": [40, 20, 10, 30],
        "Risk": ["LOW", "HIGH", "CRITICAL", "LOW"],
        "Action": ["Hold", "Reorder", "Rush Order", "Hold"]
    })
    
    def color_risk(val):
        colors = {'LOW': 'green', 'HIGH': 'orange', 'CRITICAL': 'red'}
        return f'color: {colors.get(val, "black")}; font-weight: bold'
        
    st.dataframe(inv_data.style.applymap(color_risk, subset=['Risk']), use_container_width=True)

# Navigation
page = st.sidebar.radio("Navigation", ["Demand Forecast", "Model Comparison", "Inventory Intelligence", "Cold-Start Monitor"])

if page == "Demand Forecast":
    demand_forecast_page()
elif page == "Model Comparison":
    model_comparison_page()
elif page == "Inventory Intelligence":
    inventory_intelligence_page()
elif page == "Cold-Start Monitor":
    st.title("❄️ Cold-Start Monitor")
    st.write("Tracking 200 newly launched SKUs using Cluster-Prior Blending.")
    st.progress(0.45, text="Knowledge Transfer Progress")
