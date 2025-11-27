from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd
import os
import random

app = Flask(__name__)
CORS(app)

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "crop_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "crop_data.csv")

print("BASE_DIR:", BASE_DIR)
print("MODEL_PATH:", MODEL_PATH)
print("DATA_PATH:", DATA_PATH)

# ---- Load model & dataset ----
model_data = pickle.load(open(MODEL_PATH, "rb"))
model = model_data["model"]
feature_names = model_data["feature_names"]

data = pd.read_csv(DATA_PATH)


@app.route("/crops", methods=["GET"])
def get_crops():
    crops = sorted(data["crop"].unique().tolist())
    return jsonify({"crops": crops})


@app.route("/predict", methods=["POST"])
def predict():
    content = request.json

    crop = content.get("crop")
    season = content.get("season")
    rainfall = float(content.get("rainfall"))
    area = float(content.get("area"))
    demand = float(content.get("demand"))

    input_df = pd.DataFrame([{
        "crop": crop,
        "season": season,
        "rainfall": rainfall,
        "area": area,
        "demand": demand
    }])

    input_encoded = pd.get_dummies(input_df, columns=["crop", "season"], drop_first=False)
    input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)

    pred_price = model.predict(input_encoded)[0]

    return jsonify({
        "predicted_price": float(pred_price)
    })


@app.route("/price_trend", methods=["GET"])
def price_trend():
    crop = request.args.get("crop")
    if not crop:
        return jsonify({"error": "crop query param is required"}), 400

    subset = data[data["crop"] == crop].sort_values("year")
    if subset.empty:
        return jsonify({"years": [], "prices": []})

    years = subset["year"].tolist()
    prices = subset["price"].tolist()

    return jsonify({
        "crop": crop,
        "years": years,
        "prices": prices
    })


@app.route("/live_price", methods=["GET"])
def live_price():
    crop = request.args.get("crop")
    if not crop:
        return jsonify({"error": "crop query param is required"}), 400

    subset = data[data["crop"] == crop].sort_values("year")
    if subset.empty:
        return jsonify({"crop": crop, "live_price": None})

    last_price = subset["price"].iloc[-1]
    factor = 1 + random.uniform(-0.05, 0.05)  # ±5%
    live_price = round(last_price * factor, 2)

    return jsonify({
        "crop": crop,
        "live_price": live_price
    })


@app.route("/", methods=["GET"])
def home():
    return "Crop Price Prediction API is running."


if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)
