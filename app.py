
import pickle
import pandas as pd
from flask import Flask, request, jsonify
import threading

# Initialize Flask application
app = Flask(__name__)

# Load the trained machine learning pipeline
model_filename = "bike_sales_logistic_model.pkl"

with open(model_filename, "rb") as file:
    model_pipeline = pickle.load(file)


# Prediction API endpoint
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data from the request
        data = request.get_json()

        if data is None:
            return jsonify({
                "error": "No JSON data provided."
            }), 400

        # Convert JSON input into DataFrame
        if isinstance(data, dict):
            df_input = pd.DataFrame([data])

        elif isinstance(data, list):
            if not data:
                return jsonify({
                    "error": "Input data cannot be empty."
                }), 400

            df_input = pd.DataFrame(data)

        else:
            return jsonify({
                "error": "Invalid input format. "
                         "Provide a JSON object or array."
            }), 400

        # Generate predictions
        predictions = model_pipeline.predict(df_input)

        # Return prediction results
        return jsonify({
            "predictions": predictions.tolist()
        }), 200

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


# Function to run Flask application
def run_app():
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )


# Run Flask API in a background thread
flask_thread = threading.Thread(
    target=run_app,
    daemon=True
)

flask_thread.start()

print(
    "Flask API is running at "
    "http://127.0.0.1:5000"
)


import joblib
from google.colab import files

# Extract the preprocessor from the trained pipeline
preprocessor_step = model_pipeline.named_steps['preprocessor']

# Extract the scaler transformer (first transformer in the ColumnTransformer list)
# It corresponds to ('num', StandardScaler(), num_cols)
scaler = preprocessor_step.named_transformers_['num']

# Export the scaler using joblib
scaler_filename = 'scaler.joblib'
joblib.dump(scaler, scaler_filename)
print(f"Successfully saved scaler to {scaler_filename}")

# Trigger browser download of the file
files.download(scaler_filename)
