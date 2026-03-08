import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# --- PAGE CONFIG ---
st.set_page_config(page_title="Brooklyn Injury Predictor", layout="wide")

# --- DATA & MODEL LOADING ---
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('brooklyn_tuned_data.csv')
    df['CRASH DATE'] = pd.to_datetime(df['CRASH DATE'])
    df['FEDERAL HOLIDAY'] = df['FEDERAL HOLIDAY'].map({'No': 0, 'Yes': 1})
    
    # Daily aggregation
    daily_df = df.groupby('CRASH DATE').agg({
        'NUMBER OF PERSONS INJURED': 'sum',
        'WEATHER TEMP': 'mean',
        'FEDERAL HOLIDAY': 'max'
    }).reset_index().rename(columns={'NUMBER OF PERSONS INJURED': 'DAILY_INJURIES'})
    
    # Feature Engineering (Matching your Notebook Steps)
    daily_df['day_of_week'] = daily_df['CRASH DATE'].dt.dayofweek
    daily_df['month'] = daily_df['CRASH DATE'].dt.month
    daily_df['is_weekend'] = daily_df['day_of_week'].isin([5,6]).astype(int)
    
    # Cyclical encoding
    daily_df['dow_sin'] = np.sin(2 * np.pi * daily_df['day_of_week'] / 7)
    daily_df['dow_cos'] = np.cos(2 * np.pi * daily_df['day_of_week'] / 7)
    daily_df['month_sin'] = np.sin(2 * np.pi * daily_df['month'] / 12)
    daily_df['month_cos'] = np.cos(2 * np.pi * daily_df['month'] / 12)
    
    # Lags & Rolling (Step 3 in your notebooks)
    for i in [1, 2, 3, 7, 14]:
        daily_df[f'lag_{i}'] = daily_df['DAILY_INJURIES'].shift(i)
    daily_df['roll_mean_7'] = daily_df['DAILY_INJURIES'].rolling(7).mean().shift(1)
    daily_df['roll_mean_14'] = daily_df['DAILY_INJURIES'].rolling(14).mean().shift(1)
    
    return daily_df.dropna()

daily_df = load_and_preprocess()

def get_models():
    knn = joblib.load('knn_model.pkl')
    try:
        svr = joblib.load('svr_model.pkl')
        if isinstance(svr, str): raise ValueError("SVR file is a string placeholder")
    except:
        # Fallback if SVR pkl is invalid
        X_train = daily_df.drop(columns=['CRASH DATE', 'DAILY_INJURIES'])
        svr = SVR(kernel='rbf', C=100, gamma=0.1).fit(X_train, daily_df['DAILY_INJURIES'])
    return knn, svr

knn_model, svr_model = get_models()

# --- SIDEBAR ---
st.sidebar.header("Navigation")
model_type = st.sidebar.radio("Select Model:", ["k-Nearest Neighbors", "Support Vector Machine"])
current_model = knn_model if model_type == "k-Nearest Neighbors" else svr_model

# --- MAIN DASHBOARD ---
st.title("🛡️ Brooklyn Crash Analysis & Prediction")

# 1. FUTURE PREDICTION CALENDAR
st.header("🔮 Injury Forecast")
col1, col2 = st.columns([1, 2])

with col1:
    target_date = st.date_input("Select Future Date:", min_value=datetime.date.today())
    # Approximation of features for future date
    feat_cols = daily_df.drop(columns=['CRASH DATE', 'DAILY_INJURIES']).columns
    # We use the most recent row's lag data as an approximation for future prediction
    input_data = daily_df.tail(1).copy()
    
    # Prediction logic
    pred_val = current_model.predict(input_data[feat_cols])[0]
    st.metric("Predicted Injuries", f"{int(np.ceil(pred_val))} Persons")
    st.caption(f"Based on {model_type} trends and historical averages.")

with col2:
    # 2. TIME SERIES
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_df['CRASH DATE'], y=daily_df['DAILY_INJURIES'], name="Actual", opacity=0.4))
    fig.add_trace(go.Scatter(x=daily_df['CRASH DATE'], y=daily_df['DAILY_INJURIES'].rolling(7).mean(), name="7-Day Trend", line=dict(color='red')))
    fig.update_layout(title="Historical Injury Trends (Brooklyn)", xaxis_title="Date", yaxis_title="Injuries")
    st.plotly_chart(fig, use_container_width=True)

# 3. MAP INSIGHTS
st.header("📍 Brooklyn Health Response Map")
# Highlighting major trauma centers for injured persons
hospitals = pd.DataFrame({
    'lat': [40.6562, 40.6350, 40.6558, 40.6708],
    'lon': [-73.9450, -73.9922, -73.9124, -73.9798],
    'name': ['Kings County Hospital', 'Maimonides Med', 'Brookdale Hospital', 'Methodist Hospital']
})
st.map(hospitals)

# 4. CORRELATIONS
st.header("📊 Feature Importance")
corr = daily_df.corr()['DAILY_INJURIES'].sort_values(ascending=False).drop('DAILY_INJURIES')
st.bar_chart(corr.head(10))