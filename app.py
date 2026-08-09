import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Laptop Price Prediction",
    page_icon="💻",
    layout="centered"
)

st.title("💻 Laptop Price Prediction")
st.write("Enter the laptop specifications below to predict its price.")

# Load saved model and preprocessor
try:
    model = joblib.load("models/model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
except Exception:
    model = None
    preprocessor = None

# Input fields
brand = st.selectbox(
    "Laptop Brand",
    ["Dell", "HP", "Lenovo", "Acer", "Asus", "Apple", "MSI", "Other"]
)

ram = st.number_input(
    "RAM (GB)",
    min_value=2,
    max_value=64,
    value=8,
    step=2
)

storage = st.number_input(
    "Storage (GB)",
    min_value=64,
    max_value=4096,
    value=512,
    step=64
)

screen_size = st.number_input(
    "Screen Size (inches)",
    min_value=10.0,
    max_value=18.0,
    value=15.6,
    step=0.1
)

weight = st.number_input(
    "Weight (kg)",
    min_value=0.5,
    max_value=5.0,
    value=1.8,
    step=0.1
)

cpu = st.selectbox(
    "CPU",
    ["Intel Core i3", "Intel Core i5", "Intel Core i7",
     "Intel Core i9", "AMD Ryzen 3", "AMD Ryzen 5",
     "AMD Ryzen 7", "AMD Ryzen 9", "Apple M1", "Apple M2", "Other"]
)

gpu = st.selectbox(
    "GPU",
    ["Integrated", "NVIDIA GTX", "NVIDIA RTX", "AMD Radeon", "Apple GPU", "Other"]
)

os = st.selectbox(
    "Operating System",
    ["Windows", "macOS", "Linux", "Chrome OS", "Other"]
)

if st.button("Predict Laptop Price"):
    input_data = pd.DataFrame([{
        "Brand": brand,
        "RAM": ram,
        "Storage": storage,
        "ScreenSize": screen_size,
        "Weight": weight,
        "CPU": cpu,
        "GPU": gpu,
        "OS": os
    }])

    if model is not None and preprocessor is not None:
        try:
            transformed_data = preprocessor.transform(input_data)
            prediction = model.predict(transformed_data)[0]

            st.success(f"Predicted Laptop Price: ₹{prediction:,.2f}")
        except Exception as e:
            st.error("The saved model and input columns do not match yet.")
            st.info("Train the model using the same columns used in this app.")
    else:
        st.warning("Model files are not available yet.")
        st.info("We will create model.pkl and preprocessor.pkl in the next steps.")
