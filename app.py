from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__, static_folder=os.getcwd())
CORS(app)

# Load model
model = joblib.load("pcos_model.pkl")

# Features used in training
FEATURES = [
    "Age (yrs)",
    "Weight (Kg)",
    "Height(Cm)",
    "BMI",
    "Pulse rate(bpm)",
    "Cycle(R/I)",
    "Cycle length(days)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)"
]

# Store latest sensor values
latest_sensor_data = {
    "pulse": 0,
    "temperature": 0
}

@app.route("/")
def home():
    return send_from_directory(os.getcwd(), "index.html")

# 🔵 ML Prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        sample = [float(data[feature]) for feature in FEATURES]
        df = pd.DataFrame([sample], columns=FEATURES)

        prediction = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1]

        return jsonify({
            "result": int(prediction),
            "probability": round(prob * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# 🔵 ESP32 sends data here
@app.route("/sensor", methods=["POST"])
def sensor():
    global latest_sensor_data

    data = request.get_json()

    latest_sensor_data["pulse"] = data.get("pulse", 0)
    latest_sensor_data["temperature"] = data.get("temperature", 0)

    return jsonify({"status": "received"})

# 🔵 Frontend fetches sensor data from here
@app.route("/get_sensor", methods=["GET"])
def get_sensor():
    return jsonify(latest_sensor_data)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)