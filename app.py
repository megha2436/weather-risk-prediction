import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import plotly.express as px
import plotly.graph_objects as go


# ==============================================================
# PAGE CONFIGURATION
# ==============================================================

st.set_page_config(
    page_title="AI Weather Risk System",
    page_icon="🌦️",
    layout="wide"
)


# ==============================================================
# CUSTOM CSS
# ==============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #666;
    margin-bottom: 30px;
}

.risk-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 10px;
}

.warning-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #fff3cd;
    border-left: 6px solid #ff9800;
}

</style>
""", unsafe_allow_html=True)


# ==============================================================
# TITLE
# ==============================================================

st.markdown(
    '<div class="title">🌦️ AI-Driven Hyper-Local Weather Risk System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered short-term severe weather risk prediction and early warning'
    '</div>',
    unsafe_allow_html=True
)


# ==============================================================
# CONSTANTS
# ==============================================================

DATA_PATH = "weather_data.csv"

FEATURES = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Rainfall",
    "Pressure"
]


# ==============================================================
# LOAD DATA
# ==============================================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    # Remove duplicate rows
    data = data.drop_duplicates()

    # Remove rows containing missing values
    data = data.dropna()

    return data


try:

    data = load_data()

except Exception as e:

    st.error(
        "Unable to load weather_data.csv. "
        "Make sure the file is present in the project folder."
    )

    st.stop()


# ==============================================================
# DATA VALIDATION
# ==============================================================

required_columns = FEATURES + ["Risk"]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:

    st.error(
        f"Missing columns in dataset: {missing_columns}"
    )

    st.stop()


# ==============================================================
# SIDEBAR
# ==============================================================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.info(
    "This system uses historical weather observations "
    "to train a Random Forest model and predict short-term "
    "weather risk."
)


# ==============================================================
# ENCODE TARGET
# ==============================================================

encoder = LabelEncoder()

y = encoder.fit_transform(data["Risk"])

X = data[FEATURES]


# ==============================================================
# TRAIN TEST SPLIT
# ==============================================================

try:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

except ValueError:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )


# ==============================================================
# TRAIN RANDOM FOREST
# ==============================================================

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    min_samples_split=4,
    random_state=42
)

model.fit(X_train, y_train)


# ==============================================================
# MODEL EVALUATION
# ==============================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# ==============================================================
# SIDEBAR MODEL INFORMATION
# ==============================================================

st.sidebar.metric(
    "🤖 Model Accuracy",
    f"{accuracy * 100:.1f}%"
)

st.sidebar.metric(
    "📊 Training Samples",
    len(X_train)
)

st.sidebar.metric(
    "🧪 Testing Samples",
    len(X_test)
)


# ==============================================================
# CURRENT WEATHER INPUT
# ==============================================================

st.header("📍 Current Weather Analysis")

st.write(
    "Enter current weather conditions to generate an "
    "AI-based short-term risk prediction."
)


col1, col2, col3, col4, col5 = st.columns(5)


with col1:
    temperature = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=-20.0,
        max_value=60.0,
        value=28.0
    )


with col2:
    humidity = st.number_input(
        "💧 Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )


with col3:
    wind_speed = st.number_input(
        "💨 Wind Speed (km/h)",
        min_value=0.0,
        max_value=200.0,
        value=25.0
    )


with col4:
    rainfall = st.number_input(
        "🌧️ Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=10.0
    )


with col5:
    pressure = st.number_input(
        "🧭 Pressure (hPa)",
        min_value=850.0,
        max_value=1100.0,
        value=1005.0
    )


location = st.selectbox(
    "📍 Select Location",
    [
        "Mangalore",
        "Kulur",
        "Hampankatta",
        "Surathkal",
        "Kottara",
        "Bajpe"
    ]
)


# ==============================================================
# PREDICTION
# ==============================================================

current_weather = pd.DataFrame(
    [[
        temperature,
        humidity,
        wind_speed,
        rainfall,
        pressure
    ]],
    columns=FEATURES
)


prediction = model.predict(current_weather)

risk = encoder.inverse_transform(prediction)[0]

probabilities = model.predict_proba(current_weather)[0]

class_probabilities = {
    encoder.inverse_transform([i])[0]: probabilities[i]
    for i in range(len(probabilities))
}


confidence = max(probabilities)


# ==============================================================
# RISK INFORMATION
# ==============================================================

risk_information = {

    "Low": {
        "emoji": "🟢",
        "message": "Weather conditions are currently stable.",
        "action": "Normal outdoor activities can continue."
    },

    "Moderate": {
        "emoji": "🟡",
        "message": "Changing weather conditions may develop.",
        "action": "Stay alert and monitor weather updates."
    },

    "High": {
        "emoji": "🟠",
        "message": "Potentially hazardous weather conditions detected.",
        "action": "Avoid unnecessary outdoor activities."
    },

    "Severe": {
        "emoji": "🔴",
        "message": "Severe weather conditions are likely.",
        "action": "Seek shelter and avoid outdoor activities."
    }
}


info = risk_information.get(
    risk,
    {
        "emoji": "⚠️",
        "message": "Unusual weather conditions detected.",
        "action": "Monitor local weather updates."
    }
)


# ==============================================================
# MAIN RESULT
# ==============================================================

st.divider()

st.header("🤖 AI Weather Risk Prediction")


result_col1, result_col2 = st.columns([1, 1])


with result_col1:

    st.subheader(
        f"{info['emoji']} {risk.upper()} RISK"
    )

    st.metric(
        "AI Confidence",
        f"{confidence * 100:.1f}%"
    )

    st.write(
        f"**Location:** {location}"
    )

    st.warning(
        f"⚠️ {info['message']}\n\n"
        f"Recommended Action: {info['action']}"
    )


with result_col2:

    st.subheader("📊 Risk Probability")

    probability_df = pd.DataFrame({
        "Risk Level": list(class_probabilities.keys()),
        "Probability": [
            value * 100
            for value in class_probabilities.values()
        ]
    })

    fig = px.bar(
        probability_df,
        x="Risk Level",
        y="Probability",
        text="Probability",
        title="AI Prediction Probability"
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Probability (%)",
        xaxis_title="Risk Level",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==============================================================
# WEATHER PARAMETERS
# ==============================================================

st.divider()

st.header("🌡️ Current Weather Parameters")


metric1, metric2, metric3, metric4, metric5 = st.columns(5)

metric1.metric(
    "Temperature",
    f"{temperature:.1f} °C"
)

metric2.metric(
    "Humidity",
    f"{humidity:.1f} %"
)

metric3.metric(
    "Wind Speed",
    f"{wind_speed:.1f} km/h"
)

metric4.metric(
    "Rainfall",
    f"{rainfall:.1f} mm"
)

metric5.metric(
    "Pressure",
    f"{pressure:.1f} hPa"
)


# ==============================================================
# AI EXPLANATION
# ==============================================================

st.divider()

st.header("🧠 Why Did the AI Predict This?")


importance_df = pd.DataFrame({
    "Weather Parameter": FEATURES,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=True
)


fig_importance = px.bar(
    importance_df,
    x="Importance",
    y="Weather Parameter",
    orientation="h",
    title="ML Feature Importance"
)

st.plotly_chart(
    fig_importance,
    use_container_width=True
)


# ==============================================================
# SIMPLE WEATHER RISK FACTORS
# ==============================================================

st.subheader("🔎 Detected Risk Factors")

risk_factors = []

if humidity >= 90:
    risk_factors.append(
        "💧 Very high humidity detected"
    )

if wind_speed >= 40:
    risk_factors.append(
        "💨 Strong wind speed detected"
    )

if rainfall >= 50:
    risk_factors.append(
        "🌧️ Heavy rainfall detected"
    )

if pressure <= 995:
    risk_factors.append(
        "🧭 Low atmospheric pressure detected"
    )

if temperature >= 35:
    risk_factors.append(
        "🌡️ High temperature detected"
    )


if risk_factors:

    for factor in risk_factors:
        st.write("•", factor)

else:

    st.success(
        "No major threshold-based weather hazards detected."
    )


# ==============================================================
# HYPER-LOCAL LOCATION ANALYSIS
# ==============================================================

st.divider()

st.header("📍 Hyper-Local Location Risk")


locations = {

    "Mangalore":
        (27, 92, 50, 65, 990),

    "Kulur":
        (29, 96, 60, 80, 987),

    "Hampankatta":
        (28, 70, 20, 10, 1004),

    "Surathkal":
        (30, 55, 10, 0, 1011),

    "Kottara":
        (28, 88, 35, 35, 998),

    "Bajpe":
        (26, 90, 45, 55, 992)
}


location_results = []


for location_name, readings in locations.items():

    weather_input = pd.DataFrame(
        [readings],
        columns=FEATURES
    )

    location_prediction = model.predict(
        weather_input
    )

    location_risk = encoder.inverse_transform(
        location_prediction
    )[0]

    location_prob = max(
        model.predict_proba(weather_input)[0]
    )

    location_results.append({

        "Location": location_name,

        "Temperature": readings[0],

        "Humidity": readings[1],

        "Wind Speed": readings[2],

        "Rainfall": readings[3],

        "Pressure": readings[4],

        "Risk": location_risk,

        "Confidence": location_prob * 100

    })


location_df = pd.DataFrame(
    location_results
)


# ==============================================================
# LOCATION TABLE
# ==============================================================

st.dataframe(
    location_df,
    use_container_width=True,
    hide_index=True
)


# ==============================================================
# LOCATION RISK CHART
# ==============================================================

risk_order = {
    "Low": 1,
    "Moderate": 2,
    "High": 3,
    "Severe": 4
}


location_df["Risk Score"] = (
    location_df["Risk"]
    .map(risk_order)
)


fig_locations = px.bar(
    location_df,
    x="Location",
    y="Risk Score",
    text="Risk",
    title="Hyper-Local Risk Comparison"
)

fig_locations.update_layout(
    yaxis=dict(
        tickmode="array",
        tickvals=[1, 2, 3, 4],
        ticktext=[
            "Low",
            "Moderate",
            "High",
            "Severe"
        ]
    )
)

st.plotly_chart(
    fig_locations,
    use_container_width=True
)


# ==============================================================
# AFFECTED LOCATIONS
# ==============================================================

st.divider()

st.header("🚨 Affected Locations")


severe_locations = location_df[
    location_df["Risk"].isin(
        ["High", "Severe"]
    )
]


if len(severe_locations) > 0:

    st.error(
        f"⚠️ {len(severe_locations)} location(s) "
        "require attention."
    )

    for _, row in severe_locations.iterrows():

        st.warning(
            f"📍 **{row['Location']}** — "
            f"{row['Risk']} Risk "
            f"({row['Confidence']:.1f}% confidence)"
        )

else:

    st.success(
        "No locations currently show high or severe risk."
    )


# ==============================================================
# EARLY WARNING
# ==============================================================

st.divider()

st.header("📢 Early Warning System")


if risk == "Severe":

    st.error(
        f"""
        🔴 SEVERE WEATHER WARNING — {location}

        The AI model has detected a high probability
        of severe weather conditions.

        Recommended Action:
        • Avoid outdoor activities
        • Move to a safe location
        • Monitor official weather warnings
        • Avoid flooded or exposed areas
        """
    )


elif risk == "High":

    st.warning(
        f"""
        🟠 HIGH WEATHER RISK — {location}

        Potentially hazardous weather conditions
        have been detected.

        Recommended Action:
        • Stay alert
        • Avoid unnecessary travel
        • Monitor weather updates
        """
    )


elif risk == "Moderate":

    st.warning(
        f"""
        🟡 MODERATE WEATHER RISK — {location}

        Weather conditions may change.

        Recommended Action:
        • Stay informed
        • Monitor rainfall and wind conditions
        """
    )


else:

    st.success(
        f"""
        🟢 LOW WEATHER RISK — {location}

        Current weather conditions appear stable.
        """
    )


# ==============================================================
# HISTORICAL DATA ANALYSIS
# ==============================================================

st.divider()

st.header("📈 Historical Weather Data")


tab1, tab2, tab3 = st.tabs([
    "Temperature",
    "Rainfall",
    "Risk Distribution"
])


with tab1:

    fig_temp = px.histogram(
        data,
        x="Temperature",
        nbins=20,
        title="Historical Temperature Distribution"
    )

    st.plotly_chart(
        fig_temp,
        use_container_width=True
    )


with tab2:

    fig_rain = px.histogram(
        data,
        x="Rainfall",
        nbins=20,
        title="Historical Rainfall Distribution"
    )

    st.plotly_chart(
        fig_rain,
        use_container_width=True
    )


with tab3:

    risk_counts = data["Risk"].value_counts()

    fig_risk = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        title="Historical Weather Risk Distribution"
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )


# ==============================================================
# MODEL PERFORMANCE
# ==============================================================

st.divider()

st.header("🤖 Machine Learning Model Performance")


performance_col1, performance_col2 = st.columns(2)


with performance_col1:

    st.metric(
        "Random Forest Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.write(
        """
        The Random Forest classifier learns relationships
        between historical weather parameters and observed
        weather risk levels.
        """
    )


with performance_col2:

    st.write("### Model Features")

    for feature in FEATURES:

        st.write(
            f"✓ {feature}"
        )


# ==============================================================
# DATASET PREVIEW
# ==============================================================

with st.expander("📄 View Historical Dataset"):

    st.dataframe(
        data,
        use_container_width=True
    )


# ==============================================================
# FOOTER
# ==============================================================

st.divider()

st.markdown(
    """
    <center>

    ### 🌦️ AI-Driven Hyper-Local Severe Weather Nowcasting

    **Predict • Detect • Warn**

    Built using Python • Scikit-learn • Random Forest • Streamlit • Plotly

    ⚠️ This prototype is intended for demonstration and
    should not replace official weather warnings.

    </center>
    """,
    unsafe_allow_html=True
)
