import os
import numpy as np
import pandas as pd
import joblib
from utils import HybridDeepModel, symptoms_dict, diseases_list, label_encoder

print("📦 Loading new augmented dataset...")
df_train = pd.read_csv("new dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv")

X_train = df_train.drop("diseases", axis=1).values.astype(np.float32)   # float32 saves ~50% RAM vs float64
y_train = label_encoder.transform(df_train["diseases"])

del df_train   # Free DataFrame memory (~745 MB)
import gc; gc.collect()

model = HybridDeepModel(len(symptoms_dict), len(diseases_list))

print("\n🧠 Training Hybrid Model (3 DL + 5 ML)...")
model.fit(X_train, y_train, epochs=10, batch_size=32)

os.makedirs("models", exist_ok=True)

# ✅ Correct saving
joblib.dump(model, "models/ensemble_model_augmented.joblib")

print("\n✅ Model trained and saved successfully.")
