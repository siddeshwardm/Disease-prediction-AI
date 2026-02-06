import os
import pickle
import pandas as pd
from utils import HybridDeepModel, symptoms_dict, diseases_list, label_encoder

print("📦 Loading corrected training dataset...")
df_train = pd.read_csv("datasets/training_data_fixed.csv")

X_train = df_train.drop("prognosis", axis=1).values
y_train = label_encoder.transform(df_train["prognosis"])

model = HybridDeepModel(len(symptoms_dict), len(diseases_list))

print("\n🧠 Training Hybrid Model (3 DL + 9 ML)...")
model.fit(X_train, y_train, epochs=25, batch_size=32)

os.makedirs("models", exist_ok=True)
with open("models/ensemble_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model trained and saved successfully.")
