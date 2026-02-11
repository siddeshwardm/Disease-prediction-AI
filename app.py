"""
app.py - Flask web application for the Disease Prediction System.

Routes
------
/                  Serve the prediction UI.
/api/dataset-info  Return symptom & disease lists as JSON.
/predict           Accept symptoms (JSON) and return predicted disease.
"""

from flask import Flask, request, render_template, jsonify
import numpy as np
import joblib

from src.data import symptoms_dict, diseases_list

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained ensemble model
# ---------------------------------------------------------------------------
MODEL_PATH = "models/ensemble_model_augmented.joblib"

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as exc:
    model = None
    print(f"⚠️ Model not found. Run `python -m scripts.train` first. ({exc})")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Render the main prediction page."""
    symptoms_list = sorted(s.title() for s in symptoms_dict.keys())
    return render_template("index.html", symptoms=symptoms_list)


@app.route("/api/dataset-info")
def dataset_info():
    """Return dataset coverage info for the information page."""
    symptoms_list = sorted(s.title() for s in symptoms_dict.keys())
    diseases_names = sorted(diseases_list.values())
    return jsonify({
        "total_symptoms": len(symptoms_list),
        "total_diseases": len(diseases_names),
        "symptoms": symptoms_list,
        "diseases": diseases_names,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Predict a disease from the submitted symptom list."""
    if not model:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500

    data = request.get_json()
    user_symptoms = data.get("symptoms", [])

    if not user_symptoms:
        return jsonify({"error": "Please select at least one symptom."}), 400

    # Build binary input vector
    user_symptoms_lower = [s.lower() for s in user_symptoms]
    input_vector = np.zeros(len(symptoms_dict))
    for s in user_symptoms_lower:
        if s in symptoms_dict:
            input_vector[symptoms_dict[s]] = 1

    pred_index = model.predict(np.array([input_vector]))[0]
    result = diseases_list.get(pred_index, "Unknown")

    return jsonify({
        "disease": result,
        "symptoms_count": len(user_symptoms),
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
