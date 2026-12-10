# 🌦️ AI-Driven Hyper-Local Severe Weather Nowcasting

## 📌 Project Overview

AI-Driven Hyper-Local Severe Weather Nowcasting is a machine learning-based weather risk prediction system designed to analyze weather conditions and identify potential severe weather risks.

The project uses a **Random Forest Classifier** trained on historical weather data to predict weather risk levels based on temperature, humidity, wind speed, rainfall, and atmospheric pressure.

An interactive Streamlit dashboard presents predictions, risk probabilities, weather parameters, location-based comparisons, and early warnings.

## 🎯 Objectives

- Analyze historical weather data using machine learning.
- Predict potential weather risk levels.
- Classify weather conditions into different risk categories.
- Visualize weather parameters and prediction probabilities.
- Provide location-based weather risk comparisons.
- Generate early weather warnings.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Random Forest Classifier
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly

## ⚙️ Machine Learning Algorithm

**Random Forest Classifier**

The model is trained using historical weather observations.

### Input Features

- Temperature
- Humidity
- Wind Speed
- Rainfall
- Atmospheric Pressure

### Prediction Output

The model classifies weather conditions into:

- 🟢 Low Risk
- 🟡 Moderate Risk
- 🟠 High Risk
- 🔴 Severe Risk

## ✨ Key Features

- AI-based weather risk prediction.
- Prediction confidence and probability visualization.
- Weather parameter analysis.
- Machine learning feature importance visualization.
- Hyper-local location risk comparison.
- Affected location identification.
- Automated risk-based early warning messages.
- Historical weather data visualization.
- Model accuracy evaluation.

## 📂 Project Structure

```text
AI-Weather-Nowcasting/
│
├── app.py
├── weather_data.csv
├── requirements.txt
└── README.md
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd AI-Weather-Nowcasting
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📊 Model Evaluation

The Random Forest model is evaluated using:

- Accuracy Score
- Classification Report
- Prediction Probability
- Feature Importance

## 🔮 Future Enhancements

- Integration with real-time weather APIs.
- Automatic weather data collection.
- Improved location-specific weather forecasting.
- Interactive geographical weather risk maps.
- Advanced deep learning-based prediction models.
- Real-time notification and alert systems.

## ⚠️ Disclaimer

This project is an educational machine learning prototype. Predictions are based on the available historical dataset and user-provided weather values. Location comparisons currently use predefined sample readings.

It is not a substitute for official meteorological forecasts or emergency weather warnings.

## 👩‍💻 Author

**Megha S.**

BCA – Artificial Intelligence, Machine Learning and Data Science

GitHub: [megha-s](https://github.com/megha2436)

---

⭐ If you find this project interesting, consider giving the repository a star!
