import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the trained model
model = joblib.load('models/performance_model.pkl')

# Get the EXACT feature names the model was trained on
model_features = model.feature_names_in_

st.set_page_config(page_title="Employee Performance Predictor", layout="wide")

st.title("📊 Employee Performance Prediction System")
st.markdown("---")

# Sidebar for Input
st.sidebar.header("Employee Details")

def user_input_features():
    age = st.sidebar.slider("Age", 22, 60, 30)
    projects = st.sidebar.slider("Projects Completed", 1, 20, 5)
    hours = st.sidebar.slider("Average Monthly Hours", 100, 300, 160)
    years = st.sidebar.slider("Years at Company", 1, 20, 3)
    training = st.sidebar.slider("Training Hours", 0, 100, 20)
    promotion = st.sidebar.selectbox("Promotion in Last 5 Years? (0=No, 1=Yes)", (0, 1))
    dept = st.sidebar.selectbox("Department", ("IT", "HR", "Sales", "Finance"))
    
    # Create a base dictionary with 0 for all departments
    data = {
        'Age': age,
        'Projects_Completed': projects,
        'Monthly_Hours': hours,
        'Years_at_Company': years,
        'Training_Hours': training,
        'Promotion_Last_5_Years': promotion,
        'Department_Finance': 0,
        'Department_HR': 0,
        'Department_IT': 0,
        'Department_Sales': 0
    }
    
    # Set the selected department to 1
    dept_column = f"Department_{dept}"
    if dept_column in data:
        data[dept_column] = 1
        
    # Convert to DataFrame
    df = pd.DataFrame(data, index=[0])
    
    # IMPORTANT: Reindex the dataframe to match the model's features EXACTLY
    # This fills missing columns with 0 and removes extra columns
    df = df.reindex(columns=model_features, fill_value=0)
    
    return df

input_df = user_input_features()

# Main Screen layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Input Parameters")
    st.write("These values are passed to the Random Forest model:")
    st.dataframe(input_df)

with col2:
    st.subheader("🔮 Prediction Result")
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    if prediction[0] == 1:
        st.success("🌟 HIGH PERFORMER")
        st.metric("Confidence Score", f"{np.max(prediction_proba)*100:.2f}%")
        st.write("Candidate for promotion and leadership roles.")
    else:
        st.error("📉 NEEDS IMPROVEMENT")
        st.metric("Confidence Score", f"{np.max(prediction_proba)*100:.2f}%")
        st.write("Needs targeted training or a performance review.")

st.markdown("---")
st.write("### 🚀 Business Insight")
st.info("The model uses Random Forest Classification to analyze if an employee's output metrics align with the company's high-performance benchmarks.")