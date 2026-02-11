import os
import gc

# Suppress TensorFlow info/warning logs (keep only errors)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'        # Hide INFO & WARNING from TF C++ runtime
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'        # Suppress oneDNN optimization notices

import numpy as np
import pandas as pd
import tensorflow as tf

tf.get_logger().setLevel('ERROR')                 # Hide Python-side TF warnings

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

# Limit TensorFlow memory growth to avoid OOM
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# ==============================
# Data Preparation
# ==============================
def get_mappings():
    df = pd.read_csv("new dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    encoder = LabelEncoder()
    df["prognosis_encoded"] = encoder.fit_transform(df["diseases"])
    diseases_list = {i: name for i, name in enumerate(encoder.classes_)}
    symptoms = df.columns.drop(["diseases", "prognosis_encoded"])
    symptoms_dict = {symptom: i for i, symptom in enumerate(symptoms)}
    return symptoms_dict, diseases_list, encoder

try:
    symptoms_dict, diseases_list, label_encoder = get_mappings()
except Exception as e:
    print("⚠️ Dataset not loaded (web mode):", e)
    symptoms_dict = {}
    diseases_list = {}
    label_encoder = None


# ==============================
# Deep Learning Models
# ==============================
WEIGHTS_DIR = "models/dl_weights"

def create_dense_model(input_dim, num_classes):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def create_conv_model(input_dim, num_classes):
    model = keras.Sequential([
        layers.Input(shape=(input_dim, 1)),
        layers.Conv1D(64, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def create_attention_model(input_dim, num_classes):
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation='relu')(inputs)
    attention_probs = layers.Dense(128, activation='softmax', name='attention_vec')(x)
    x = layers.Multiply()([x, attention_probs])
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def _clear_tf_memory():
    """Fully clear TensorFlow memory between model trainings."""
    tf.keras.backend.clear_session()
    gc.collect()


# ==============================
# Hybrid Ensemble Class
# ==============================
class HybridDeepModel:
    def __init__(self, input_dim, num_classes):
        self.input_dim = input_dim
        self.num_classes = num_classes

        # DL models are created on-demand (not all at once) to save memory
        self.dl_models = {}

        # Machine Learning models (only fast ones for large datasets)
        self.ml_models = {
            "logreg": LogisticRegression(max_iter=1000, n_jobs=-1),
            "nb": GaussianNB(),
            "dt": DecisionTreeClassifier(),
            "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1),
            "xgb": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", n_jobs=-1),
        }

    def fit(self, X, y, epochs=25, batch_size=32):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)

        # ---- Train Dense Model ----
        print("\nTraining Dense Model...")
        _clear_tf_memory()
        dense = create_dense_model(self.input_dim, self.num_classes)
        dense.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
        dense.save_weights(os.path.join(WEIGHTS_DIR, "dense.weights.h5"))
        del dense
        _clear_tf_memory()

        # ---- Train Conv1D Model ----
        print("\nTraining Conv1D Model...")
        conv = create_conv_model(self.input_dim, self.num_classes)
        X_conv = np.expand_dims(X, axis=-1)
        conv.fit(X_conv, y, epochs=epochs, batch_size=batch_size, verbose=1)
        conv.save_weights(os.path.join(WEIGHTS_DIR, "conv.weights.h5"))
        del conv, X_conv
        _clear_tf_memory()

        # ---- Train Attention Model ----
        print("\nTraining Attention Model...")
        attention = create_attention_model(self.input_dim, self.num_classes)
        attention.fit(X, y, epochs=epochs, batch_size=32, verbose=1)
        attention.save_weights(os.path.join(WEIGHTS_DIR, "attention.weights.h5"))
        del attention
        _clear_tf_memory()

        # ---- Machine Learning (sampled data: 10 rows per disease) ----
        print("\nTraining ML Models (sampled data: 10 rows per disease)...")
        unique_classes = np.unique(y)
        sample_indices = []
        for cls in unique_classes:
            cls_indices = np.where(y == cls)[0]
            n_samples = min(10, len(cls_indices))
            sample_indices.extend(np.random.choice(cls_indices, n_samples, replace=False))

        X_sampled = X[sample_indices]
        y_sampled = y[sample_indices]
        print(f"  → Sampled {len(X_sampled)} rows from {len(unique_classes)} diseases")

        for name, model in self.ml_models.items():
            print(f"  → {name.upper()}")
            model.fit(X_sampled, y_sampled)

        # ---- Reload DL models for prediction (lightweight) ----
        print("\nReloading DL models for ensemble prediction...")
        self._load_dl_models()

    def _load_dl_models(self):
        """Recreate DL architectures and load saved weights."""
        _clear_tf_memory()
        self.dl_models = {
            "dense": create_dense_model(self.input_dim, self.num_classes),
            "conv": create_conv_model(self.input_dim, self.num_classes),
            "attention": create_attention_model(self.input_dim, self.num_classes),
        }
        self.dl_models["dense"].load_weights(os.path.join(WEIGHTS_DIR, "dense.weights.h5"))
        self.dl_models["conv"].load_weights(os.path.join(WEIGHTS_DIR, "conv.weights.h5"))
        self.dl_models["attention"].load_weights(os.path.join(WEIGHTS_DIR, "attention.weights.h5"))

    def predict(self, X):
        # If DL models aren't loaded yet (e.g. loaded from joblib), reload them
        if not self.dl_models:
            self._load_dl_models()

        X_conv = np.expand_dims(X, axis=-1)
        preds = []

        # Deep learning predictions
        preds.append(self.dl_models["dense"].predict(X, verbose=0))
        preds.append(self.dl_models["conv"].predict(X_conv, verbose=0))
        preds.append(self.dl_models["attention"].predict(X, verbose=0))

        # Machine learning predictions
        for name, model in self.ml_models.items():
            if hasattr(model, "predict_proba"):
                preds.append(model.predict_proba(X))
            else:
                onehot = np.zeros((len(X), len(diseases_list)))
                y_pred = model.predict(X)
                onehot[np.arange(len(y_pred)), y_pred] = 1
                preds.append(onehot)

        # Average all probabilities
        avg_pred = np.mean(preds, axis=0)
        return np.argmax(avg_pred, axis=1)

    def __getstate__(self):
        """Custom pickling - exclude Keras models (saved as weight files)."""
        state = self.__dict__.copy()
        state['dl_models'] = {}  # Don't serialize Keras models
        return state

    def __setstate__(self, state):
        """Custom unpickling - DL models will be reloaded on first predict."""
        self.__dict__.update(state)
