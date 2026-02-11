import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from utils import symptoms_dict, diseases_list, label_encoder

print("📦 Loading trained model...")
model = joblib.load("models/ensemble_model_augmented.joblib")

print("📦 Loading dataset for evaluation...")
df = pd.read_csv("new dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv")

X = df.drop("diseases", axis=1).values
y = label_encoder.transform(df["diseases"])

# Use a held-out test split for evaluation
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n📊 Evaluating Hybrid Model on {len(X_test)} test samples...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🏆 Hybrid Ensemble Accuracy: {acc*100:.2f}%")

print("\n🧾 Classification Report:")
print(classification_report(y_test, y_pred, target_names=list(diseases_list.values())))
