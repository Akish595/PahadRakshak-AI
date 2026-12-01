
import streamlit as st
import pandas as pd
import joblib
import folium
from streamlit_folium import st_folium
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="PahadRakshak AI",
    page_icon="🏔️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
}
[data-testid="stSidebar"] {
    background-color: #162033;
}
[data-testid="stMetric"] {
    background-color: #162033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
</style>
""", unsafe_allow_html=True)

model = joblib.load("model.pkl")
data = pd.read_csv("landslide_data.csv")

X = data.drop("risk", axis=1)
y = data["risk"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

locations = {
    "Shimla": [31.1048, 77.1734],
    "Manali": [32.2396, 77.1887],
    "Mandi": [31.5892, 76.9182],
    "Kullu": [31.9579, 77.1095],
    "Solan": [30.9045, 77.0967],
    "Kinnaur": [31.536, 78.273],
    "Chamba": [32.5534, 76.1258]
}

st.sidebar.title("🏔️ PahadRakshak AI")
st.sidebar.caption("Environmental Control Panel")

location = st.sidebar.selectbox(
    "Select Location", list(locations.keys())
)

rainfall = st.sidebar.slider(
    "Rainfall (mm)", 0, 300, 100
)

slope = st.sidebar.slider(
    "Slope Angle (°)", 5, 70, 30
)

moisture = st.sidebar.slider(
    "Soil Moisture (%)", 10, 100, 50
)

temperature = st.sidebar.slider(
    "Temperature (°C)", 0, 40, 20
)

elevation = st.sidebar.slider(
    "Elevation (m)", 500, 3500, 2000
)

st.title("🏔️ PahadRakshak AI")
st.subheader("Intelligent Landslide Risk Analysis")
st.caption("Himalayan Region | AI & Machine Learning")

st.info(
    "Academic prototype using synthetic data. "
    "Not a real-world disaster warning system."
)

a, b, c, d = st.columns(4)

a.metric("Model Accuracy", f"{accuracy:.1%}")
b.metric("Dataset Records", len(data))
c.metric("Locations", len(locations))
d.metric("Model Status", "Active")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🛡️ Risk Prediction",
    "🗺️ Risk Map",
    "📊 Model Analytics"
])

inputs = pd.DataFrame([{
    "rainfall": rainfall,
    "slope": slope,
    "soil_moisture": moisture,
    "temperature": temperature,
    "elevation": elevation
}])

risk = model.predict(inputs)[0]
probabilities = model.predict_proba(inputs)[0]
confidence = max(probabilities) * 100

with tab1:

    st.header("Environmental Monitoring")

    x, y, z = st.columns(3)

    x.metric("Rainfall", f"{rainfall} mm")
    y.metric("Slope", f"{slope}°")
    z.metric("Soil Moisture", f"{moisture}%")

    if st.button("Analyze Landslide Risk"):

        st.subheader(f"Risk Assessment: {location}")

        if risk == "High":
            st.error("🔴 HIGH RISK - Simulated Alert")

        elif risk == "Medium":
            st.warning("🟡 MEDIUM RISK")

        else:
            st.success("🟢 LOW RISK")

        st.metric(
            "Model Confidence",
            f"{confidence:.1f}%"
        )

        st.progress(float(confidence / 100))

        chart = pd.DataFrame({
            "Risk": model.classes_,
            "Score": probabilities * 100
        })

        st.bar_chart(chart.set_index("Risk"))

        st.caption(
            "Confidence represents model output, "
            "not actual landslide probability."
        )

with tab2:

    st.header("Himachal Pradesh Risk Map")

    colors = {
        "High": "red",
        "Medium": "orange",
        "Low": "green"
    }

    risk_map = folium.Map(
        location=locations[location],
        zoom_start=10
    )

    folium.Marker(
        location=locations[location],
        popup=f"{location}: {risk} (Simulated)",
        tooltip=f"{location} - {risk}",
        icon=folium.Icon(
            color=colors[risk],
            icon="info-sign"
        )
    ).add_to(risk_map)

    st_folium(
        risk_map,
        width=1100,
        height=500,
        returned_objects=[]
    )

    st.caption(
        "Red: High | Orange: Medium | Green: Low"
    )

    st.caption(
        "Map marker represents manual input "
        "simulation, not live geographic risk."
    )

with tab3:

    st.header("Machine Learning Performance")

    st.metric(
        "Synthetic Test Accuracy",
        f"{accuracy:.2%}"
    )

    st.write("Algorithm: Random Forest Classifier")
    st.write("Training Dataset: Synthetic Data")

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.subheader("Dataset Risk Distribution")

    st.bar_chart(data["risk"].value_counts())

    st.subheader("Dataset Preview")

    st.dataframe(data.head(20))

st.divider()

st.caption(
    "PahadRakshak AI | B.Tech CSE AI | "
    "Final Year Academic Project"
)

import requests

st.divider()
st.header("🌦️ Live Weather Monitoring")

@st.cache_data(ttl=300)
def get_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "rain,wind_speed_10m"
        ),
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        url, params=params, timeout=10
    )
    response.raise_for_status()

    return response.json()["current"]

try:
    lat, lon = locations[location]

    weather = get_weather(lat, lon)

    st.subheader(f"Current Weather: {location}")

    w1, w2, w3, w4 = st.columns(4)

    w1.metric(
        "🌡️ Temperature",
        f"{weather['temperature_2m']} °C"
    )

    w2.metric(
        "💧 Humidity",
        f"{weather['relative_humidity_2m']}%"
    )

    w3.metric(
        "🌧️ Recent Rain",
        f"{weather['rain']} mm"
    )

    w4.metric(
        "💨 Wind Speed",
        f"{weather['wind_speed_10m']} km/h"
    )

    st.success("Weather API Connected Successfully")

    st.caption(
        f"Weather model time: {weather['time']} IST"
    )

    st.caption(
        "Source: Open-Meteo | "
        "Weather values are model-based estimates."
    )

except Exception:
    st.warning(
        "Weather data unavailable. "
        "Please check your internet connection."
    )

import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

with tab3:

    st.divider()
    st.subheader("Confusion Matrix")

    test_predictions = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=model.classes_
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title("Random Forest Performance")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        test_predictions,
        output_dict=True
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(3)
    )

    st.caption(
        "Evaluation on 400 synthetic test records."
    )


from datetime import datetime

st.divider()
st.header("📥 Download Risk Report")

report_input = pd.DataFrame([{
    "rainfall": rainfall,
    "slope": slope,
    "soil_moisture": moisture,
    "temperature": temperature,
    "elevation": elevation
}])

report_input = report_input[model.feature_names_in_]

report_risk = model.predict(report_input)[0]

report_text = f"""
PAHADRAKSHAK AI
Landslide Risk Assessment Report
--------------------------------

Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}
Location: {location}

Environmental Parameters:
Rainfall: {rainfall} mm
Slope: {slope} degrees
Soil Moisture: {moisture}%
Temperature: {temperature} C
Elevation: {elevation} m

Predicted Risk: {report_risk}

Algorithm: Random Forest Classifier

Academic prototype using synthetic data.
Not for real-world disaster warnings.
"""

st.download_button(
    label="📥 Download Risk Report",
    data=report_text,
    file_name="PahadRakshak_Risk_Report.txt",
    mime="text/plain"
)

st.divider()
st.header("📋 Prediction History")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if st.button("💾 Save Current Prediction"):

    record = {
        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Location": location,
        "Rainfall (mm)": rainfall,
        "Slope": slope,
        "Soil Moisture (%)": moisture,
        "Temperature": temperature,
        "Elevation": elevation,
        "Predicted Risk": report_risk
    }

    st.session_state.prediction_history.append(record)

    st.success("Prediction Saved Successfully!")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(history_df)

    st.download_button(
        label="📥 Download Prediction History",
        data=history_df.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No saved predictions yet.")

st.caption(
    "Session-based history of simulated risk predictions."
)
