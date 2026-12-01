import streamlit as st
import pandas as pd
import joblib
import folium
import requests
import matplotlib.pyplot as plt

from datetime import datetime
from streamlit_folium import st_folium
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)


st.set_page_config(
    page_title="PahadRakshak AI | Himalayan Intelligence",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #07111f;
        --panel: #101f33;
        --panel-2: #142941;
        --line: rgba(148, 163, 184, .20);
        --cyan: #38bdf8;
        --mint: #5eead4;
        --muted: #9fb2c8;
        --white: #edf6ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 80% 0%, rgba(14, 116, 144, .18), transparent 28%),
            radial-gradient(circle at 0% 35%, rgba(30, 64, 175, .13), transparent 30%),
            linear-gradient(135deg, #07111f 0%, #0a1728 55%, #07111f 100%);
        color: var(--white);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, .78);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243a 0%, #0b192b 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: #e6f3ff;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #eaf7ff !important;
        letter-spacing: -.035em;
    }

    h1 {
        font-weight: 800 !important;
    }

    h2, h3 {
        font-weight: 700 !important;
    }

    p, label, .stCaption {
        color: #b8c9dc;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(20, 41, 65, .96), rgba(13, 29, 48, .96));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 12px 28px rgba(0, 0, 0, .16);
    }

    [data-testid="stMetricLabel"] {
        color: #a9c0d8 !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #f3f9ff !important;
        font-weight: 800;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 30px 32px;
        border-radius: 24px;
        border: 1px solid rgba(56, 189, 248, .28);
        background:
            radial-gradient(circle at 88% 20%, rgba(45, 212, 191, .22), transparent 25%),
            linear-gradient(115deg, rgba(15, 41, 66, .98), rgba(10, 25, 44, .96));
        box-shadow: 0 22px 55px rgba(0, 0, 0, .22);
        margin-bottom: 22px;
    }

    .hero-kicker {
        color: #5eead4;
        text-transform: uppercase;
        letter-spacing: .18em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: 10px;
    }

    .hero-title {
        color: #f2faff;
        font-size: clamp(2rem, 4vw, 3.4rem);
        line-height: 1.04;
        font-weight: 800;
        letter-spacing: -.055em;
        margin: 0;
    }

    .hero-subtitle {
        color: #b9d3e8;
        font-size: 1.05rem;
        margin-top: 12px;
        max-width: 720px;
    }

    .hero-chip {
        display: inline-block;
        margin-top: 17px;
        padding: 7px 12px;
        border: 1px solid rgba(94, 234, 212, .35);
        border-radius: 999px;
        color: #99f6e4;
        background: rgba(13, 148, 136, .12);
        font-size: .78rem;
        font-weight: 700;
    }

    .section-label {
        color: #5eead4;
        text-transform: uppercase;
        letter-spacing: .15em;
        font-size: .72rem;
        font-weight: 800;
        margin: 4px 0 8px 0;
    }

    .notice {
        border: 1px solid rgba(56, 189, 248, .25);
        border-left: 4px solid #38bdf8;
        background: rgba(14, 116, 144, .12);
        padding: 13px 16px;
        border-radius: 12px;
        color: #c9e7f8;
        margin: 12px 0 20px 0;
        font-size: .9rem;
    }

    .risk-card {
        border-radius: 18px;
        padding: 20px 22px;
        margin: 12px 0;
        border: 1px solid var(--line);
        background: linear-gradient(145deg, rgba(20, 41, 65, .98), rgba(11, 27, 45, .98));
    }

    .risk-high {
        border-color: rgba(248, 113, 113, .55);
        background: linear-gradient(110deg, rgba(127, 29, 29, .35), rgba(69, 10, 10, .22));
    }

    .risk-medium {
        border-color: rgba(251, 191, 36, .55);
        background: linear-gradient(110deg, rgba(120, 73, 10, .32), rgba(69, 43, 10, .20));
    }

    .risk-low {
        border-color: rgba(74, 222, 128, .48);
        background: linear-gradient(110deg, rgba(20, 83, 45, .32), rgba(10, 55, 38, .20));
    }

    .risk-title {
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 4px;
    }

    .risk-note {
        color: #c3d1df;
        font-size: .88rem;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, .45);
        background: linear-gradient(100deg, #087eae, #2563eb);
        color: white;
        font-weight: 700;
        min-height: 2.8rem;
        box-shadow: 0 8px 22px rgba(37, 99, 235, .18);
        transition: .2s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #67e8f9;
        color: white;
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(56, 189, 248, .22);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(12, 29, 48, .72);
        border: 1px solid var(--line);
        padding: 7px;
        border-radius: 15px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        color: #b8c9dc;
        font-weight: 700;
        padding: 10px 16px;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(8, 126, 174, .24);
        color: #7dd3fc !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: rgba(148, 163, 184, .18);
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    loaded_model = joblib.load("model.pkl")
    loaded_data = pd.read_csv("landslide_data.csv")
    return loaded_model, loaded_data

model, data = load_assets()

if "risk" not in data.columns:
    st.error("Dataset error: 'risk' column was not found in landslide_data.csv.")
    st.stop()

feature_columns = [c for c in data.columns if c != "risk"]
X = data[feature_columns]
y = data["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

accuracy = accuracy_score(y_test, model.predict(X_test))

locations = {
    "Shimla": [31.1048, 77.1734],
    "Manali": [32.2396, 77.1887],
    "Mandi": [31.5892, 76.9182],
    "Kullu": [31.9579, 77.1095],
    "Solan": [30.9045, 77.0967],
    "Kinnaur": [31.536, 78.273],
    "Chamba": [32.5534, 76.1258],
}

st.sidebar.markdown("## 🏔️ PahadRakshak AI")
st.sidebar.caption("HIMALAYAN INTELLIGENCE CONSOLE")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📍 Monitoring controls")

location = st.sidebar.selectbox("Select location", list(locations.keys()))
rainfall = st.sidebar.slider("Rainfall (mm)", 0, 300, 100)
slope = st.sidebar.slider("Slope angle (°)", 5, 70, 30)
moisture = st.sidebar.slider("Soil moisture (%)", 10, 100, 50)
temperature = st.sidebar.slider("Temperature (°C)", 0, 40, 20)
elevation = st.sidebar.slider("Elevation (m)", 500, 3500, 2000)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="padding:13px;border-radius:13px;background:rgba(56,189,248,.10);
    border:1px solid rgba(56,189,248,.22);">
      <div style="font-size:.72rem;letter-spacing:.12em;color:#7dd3fc;font-weight:800;">
      SYSTEM MODE</div>
      <div style="font-size:1rem;color:#eaf7ff;font-weight:700;margin-top:5px;">
      Academic simulation</div>
      <div style="font-size:.78rem;color:#a9c0d8;margin-top:5px;">
      Synthetic dataset • Not an operational warning service</div>
    </div>
    """,
    unsafe_allow_html=True,
)

input_values = {
    "rainfall": rainfall,
    "slope": slope,
    "soil_moisture": moisture,
    "temperature": temperature,
    "elevation": elevation,
}
input_df = pd.DataFrame([input_values]).reindex(columns=feature_columns)

risk = str(model.predict(input_df)[0])
probabilities = model.predict_proba(input_df)[0]
confidence = float(max(probabilities) * 100)

risk_colors = {"High": "red", "Medium": "orange", "Low": "green"}
risk_class = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}
risk_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}


st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker">Himalayan region • AI & machine learning</div>
      <div class="hero-title">🏔️ PahadRakshak AI</div>
      <div class="hero-subtitle">
        Intelligent landslide risk analysis and environmental monitoring
        for a clearer view of simulated terrain-risk scenarios.
      </div>
      <span class="hero-chip">◆ MODEL STATUS: ACTIVE</span>
      <span class="hero-chip" style="margin-left:7px;">◆ LOCATION: {location.upper()}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="notice">Academic prototype using synthetic data. '
    'Predictions and confidence scores are model outputs, not real-world '
    'landslide probabilities or emergency warnings.</div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Synthetic test accuracy", f"{accuracy:.1%}")
k2.metric("Dataset records", f"{len(data):,}")
k3.metric("Monitored locations", str(len(locations)))
k4.metric("Prediction classes", str(len(model.classes_)))

tab_prediction, tab_map, tab_weather, tab_analytics, tab_reports = st.tabs(
    [
        "🛡️ Risk intelligence",
        "🗺️ Risk map",
        "🌦️ Live weather",
        "📊 Model insights",
        "📁 Reports & history",
    ]
)

with tab_prediction:
    st.markdown('<div class="section-label">01 / Environmental inputs</div>', unsafe_allow_html=True)
    st.header(f"Risk assessment • {location}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rainfall", f"{rainfall} mm")
    c2.metric("Slope", f"{slope}°")
    c3.metric("Soil moisture", f"{moisture}%")
    c4.metric("Temperature", f"{temperature} °C")
    c5.metric("Elevation", f"{elevation:,} m")

    st.markdown("---")
    st.markdown('<div class="section-label">02 / AI model output</div>', unsafe_allow_html=True)

    left, right = st.columns([1.25, 1])
    with left:
        if st.button("⚡ Run landslide risk analysis", use_container_width=True):
            st.session_state["analysis_ran"] = True
            st.session_state["last_prediction"] = {
                "location": location,
                "risk": risk,
                "confidence": confidence,
                "rainfall": rainfall,
                "slope": slope,
                "soil_moisture": moisture,
                "temperature": temperature,
                "elevation": elevation,
                "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            }

        if st.session_state.get("analysis_ran", False):
            st.markdown(
                f"""
                <div class="risk-card {risk_class.get(risk, '')}">
                  <div class="section-label">SIMULATED MODEL ASSESSMENT</div>
                  <div class="risk-title">{risk_emoji.get(risk, 'ℹ️')} {risk.upper()} RISK</div>
                  <div class="risk-note">Selected location: {location} • Model confidence: {confidence:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Model confidence", f"{confidence:.1f}%")
            st.progress(min(max(confidence / 100, 0.0), 1.0))
            st.caption("Confidence is the model's confidence in its predicted class; it is not a calibrated real-world landslide probability.")
        else:
            st.info("Adjust the environmental controls, then run the analysis to display the model assessment.")

    with right:
        probability_frame = pd.DataFrame(
            {"Risk class": model.classes_, "Model score (%)": probabilities * 100}
        ).set_index("Risk class")
        st.markdown("#### Class score breakdown")
        st.bar_chart(probability_frame, use_container_width=True)
        st.caption("Scores shown are model output for the current input values.")


with tab_map:
    st.markdown('<div class="section-label">03 / Geospatial view</div>', unsafe_allow_html=True)
    st.header("Himachal Pradesh monitoring map")
    st.write(
        f"Selected simulation point: **{location}**. The marker colour reflects "
        "the current input scenario's model class."
    )

    risk_map = folium.Map(
        location=locations[location],
        zoom_start=10,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    folium.CircleMarker(
        location=locations[location],
        radius=12,
        color=risk_colors.get(risk, "blue"),
        fill=True,
        fill_color=risk_colors.get(risk, "blue"),
        fill_opacity=0.9,
        tooltip=f"{location} • {risk} risk (simulation)",
        popup=(
            f"<b>{location}</b><br>"
            f"Simulated model class: {risk}<br>"
            f"Confidence: {confidence:.1f}%"
        ),
    ).add_to(risk_map)

    folium.Marker(
        location=locations[location],
        tooltip=f"{location} selected",
        icon=folium.Icon(color=risk_colors.get(risk, "blue"), icon="info-sign"),
    ).add_to(risk_map)

    st_folium(risk_map, width=None, height=520, returned_objects=[])
    st.caption(
        "Map marker represents the selected location and current manual-input simulation. "
        "It does not show measured or live geographic landslide risk."
    )


@st.cache_data(ttl=300)
def get_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,rain,wind_speed_10m",
        "timezone": "Asia/Kolkata",
    }
    response = requests.get(url, params=params, timeout=12)
    response.raise_for_status()
    return response.json()["current"]

with tab_weather:
    st.markdown('<div class="section-label">04 / Weather intelligence</div>', unsafe_allow_html=True)
    st.header(f"Live weather • {location}")
    try:
        lat, lon = locations[location]
        weather = get_weather(lat, lon)
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("🌡️ Temperature", f"{weather['temperature_2m']} °C")
        w2.metric("💧 Humidity", f"{weather['relative_humidity_2m']}%")
        w3.metric("🌧️ Recent rain", f"{weather['rain']} mm")
        w4.metric("💨 Wind speed", f"{weather['wind_speed_10m']} km/h")
        st.success("Weather API connected successfully")
        st.caption(f"Weather model time: {weather['time']} (Asia/Kolkata)")
        st.caption("Source: Open-Meteo. Weather values are model-based estimates.")
    except Exception as exc:
        st.warning("Weather data is currently unavailable. Check your internet connection and try again.")
        st.caption(f"Technical detail: {type(exc).__name__}")


with tab_analytics:
    st.markdown('<div class="section-label">05 / Explainable model insights</div>', unsafe_allow_html=True)
    st.header("Machine learning performance")
    st.metric("Synthetic test accuracy", f"{accuracy:.2%}")
    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Training data:** Synthetic academic dataset")

    if hasattr(model, "feature_importances_"):
        st.subheader("Feature importance")
        importance = pd.DataFrame(
            {
                "Feature": feature_columns,
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        st.bar_chart(importance.set_index("Feature"), use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)

    st.subheader("Dataset risk distribution")
    st.bar_chart(data["risk"].value_counts(), use_container_width=True)

    st.subheader("Confusion matrix")
    test_predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, test_predictions, labels=model.classes_)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor("#101f33")
    ax.set_facecolor("#101f33")
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Random Forest • Synthetic test set", color="#eaf7ff")
    ax.tick_params(colors="#dbeafe")
    ax.xaxis.label.set_color("#dbeafe")
    ax.yaxis.label.set_color("#dbeafe")
    for spine in ax.spines.values():
        spine.set_color("#52657a")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Classification report")
    report = classification_report(
        y_test,
        test_predictions,
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    with st.expander("Preview synthetic dataset"):
        st.dataframe(data.head(20), use_container_width=True)

    st.caption(f"Evaluation uses a held-out synthetic test split of {len(X_test)} records.")

with tab_reports:
    st.markdown('<div class="section-label">06 / Documentation centre</div>', unsafe_allow_html=True)
    st.header("Risk report & prediction history")

    report_risk = risk
    report_text = f"""
PAHADRAKSHAK AI
Landslide Risk Assessment Report
================================

Date & Time: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')} (local system time)
Location: {location}

Environmental Parameters:
Rainfall: {rainfall} mm
Slope: {slope} degrees
Soil Moisture: {moisture}%
Temperature: {temperature} C
Elevation: {elevation} m

Predicted Risk Class: {report_risk}
Model Confidence: {confidence:.1f}%

Algorithm: Random Forest Classifier
Dataset: Synthetic academic dataset

DISCLAIMER:
Academic prototype using synthetic data.
Not for real-world disaster warnings or emergency decisions.
"""
    st.download_button(
        "📥 Download current risk report",
        data=report_text,
        file_name="PahadRakshak_Risk_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("📋 Prediction history")
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    save_col, clear_col = st.columns(2)
    with save_col:
        if st.button("💾 Save current prediction", use_container_width=True):
            record = {
                "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Location": location,
                "Rainfall (mm)": rainfall,
                "Slope (°)": slope,
                "Soil Moisture (%)": moisture,
                "Temperature (°C)": temperature,
                "Elevation (m)": elevation,
                "Predicted Risk": report_risk,
                "Model Confidence (%)": round(confidence, 1),
            }
            st.session_state.prediction_history.append(record)
            st.success("Prediction saved in this session.")

    if st.session_state.prediction_history:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        h1, h2 = st.columns(2)
        with h1:
            st.download_button(
                "⬇️ Download prediction history (CSV)",
                data=history_df.to_csv(index=False),
                file_name="PahadRakshak_Prediction_History.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with h2:
            if st.button("🗑️ Clear session history", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()
    else:
        st.info("No saved predictions yet. Run a scenario and save it here.")

    st.caption("History is session-based and may reset when the app session ends.")

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:10px 0 4px 0;">
      <div style="color:#7dd3fc;font-weight:800;letter-spacing:.08em;">
        PAHADRAKSHAK AI
      </div>
      <div style="color:#91a7bd;font-size:.82rem;margin-top:5px;">
        B.Tech CSE (AI) • Final Year Academic Project • Himalayan Region
      </div>
      <div style="color:#71869d;font-size:.72rem;margin-top:8px;">
        Academic simulation only — not an operational disaster warning system.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
