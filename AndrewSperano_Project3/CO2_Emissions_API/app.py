
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained XGBoost pipeline
model = joblib.load("xgboost_co2_model.pkl")

# Required input features
required_features = [
    "Make",
    "Vehicle Class",
    "Engine Size(L)",
    "Cylinders",
    "Transmission",
    "Fuel Type",
    "Fuel Consumption City (L/100 km)",
    "Fuel Consumption Hwy (L/100 km)",
    "Fuel Consumption Comb (L/100 km)"
]

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "Input must be a JSON object."}), 400

        missing_features = [
            feature for feature in required_features
            if feature not in data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing required features.",
                "missing_features": missing_features
            }), 400

        input_data = pd.DataFrame(
            [[data[feature] for feature in required_features]],
            columns=required_features
        )

        numeric_features = [
            "Engine Size(L)",
            "Cylinders",
            "Fuel Consumption City (L/100 km)",
            "Fuel Consumption Hwy (L/100 km)",
            "Fuel Consumption Comb (L/100 km)"
        ]

        for feature in numeric_features:
            input_data[feature] = pd.to_numeric(
                input_data[feature], errors="raise"
            )

        prediction = model.predict(input_data)[0]

        return jsonify({
            "predicted_co2_emissions_g_km": round(float(prediction), 2)
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Invalid input. Check that numerical values are valid."
        }), 400

    except Exception:
        return jsonify({
            "error": "An internal prediction error occurred."
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
