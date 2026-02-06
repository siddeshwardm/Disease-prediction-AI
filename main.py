from flask import Flask, request, render_template, jsonify
import numpy as np
import pickle
from utils import symptoms_dict, diseases_list

app = Flask(__name__)

try:
    model = pickle.load(open("models/ensemble_model.pkl", "rb"))
    print("✅ Model loaded successfully.")
except:
    model = None
    print("⚠️ Model not found. Run train_model.py first.")

@app.route("/")
def index():
    # Pass symptoms list to template
    symptoms_list = sorted([s.replace("_", " ").title() for s in symptoms_dict.keys()])
    return render_template("index.html", symptoms=symptoms_list)

@app.route("/predict", methods=["POST"])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500

    data = request.get_json()
    user_symptoms = data.get("symptoms", [])
    
    if not user_symptoms:
        return jsonify({"error": "Please select at least one symptom."}), 400
    
    # Convert user-friendly names back to internal format
    user_symptoms_internal = [s.lower().replace(" ", "_") for s in user_symptoms]
    
    input_vector = np.zeros(len(symptoms_dict))
    for s in user_symptoms_internal:
        if s in symptoms_dict:
            input_vector[symptoms_dict[s]] = 1

    pred_index = model.predict(np.array([input_vector]))[0]
    result = diseases_list.get(pred_index, "Unknown")
    
    return jsonify({
        "disease": result,
        "symptoms_count": len(user_symptoms)
    })

if __name__ == "__main__":
    app.run(debug=True)
