import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from utils import symptoms_dict, diseases_list, label_encoder

print("📦 Loading trained model...")
model = pickle.load(open("models/ensemble_model.pkl", "rb"))

df_test = pd.read_csv("datasets/test_data_fixed.csv")
X_test = df_test.drop("prognosis", axis=1).values
y_test = label_encoder.transform(df_test["prognosis"])

print("\n📊 Evaluating Hybrid Model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🏆 Hybrid Ensemble Accuracy: {acc*100:.2f}%")

print("\n🧾 Classification Report:")
print(classification_report(y_test, y_pred, target_names=list(diseases_list.values())))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, cmap='Blues', annot=False)
plt.title(f'Confusion Matrix (Accuracy: {acc*100:.2f}%)')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
