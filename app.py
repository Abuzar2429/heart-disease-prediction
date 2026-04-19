import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

# Load models
lr = pickle.load(open('lr_model.pkl', 'rb'))
rf = pickle.load(open('rf_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
nn_model = tf.keras.models.load_model('nn_model.keras')

st.title("❤️ Heart Disease Prediction App")
st.write("Enter the patient details below:")

# Input fields
age = st.slider("Age", 20, 80, 50)
sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.slider("Resting Blood Pressure", 80, 200, 120)
chol = st.slider("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120mg/dl", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
restecg = st.selectbox("Resting ECG Results (0-2)", [0, 1, 2])
thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope of ST Segment (0-2)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0-4)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thalassemia (0-3)", [0, 1, 2, 3])

# Predict button
if st.button("🔍 Predict"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                            restecg, thalach, exang, oldpeak, slope, ca, thal]])
    input_scaled = scaler.transform(input_data)

    lr_result = lr.predict(input_scaled)[0]
    rf_result = rf.predict(input_scaled)[0]
    nn_result = (nn_model.predict(input_scaled) > 0.5).astype(int)[0][0]

    st.subheader("Results:")
    st.write(f"**Logistic Regression:** {'🔴 Heart Disease' if lr_result == 1 else '🟢 No Heart Disease'}")
    st.write(f"**Random Forest:** {'🔴 Heart Disease' if rf_result == 1 else '🟢 No Heart Disease'}")
    st.write(f"**Neural Network:** {'🔴 Heart Disease' if nn_result == 1 else '🟢 No Heart Disease'}")