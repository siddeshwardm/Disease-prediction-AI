import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import joblib

# ==============================
# Data Preparation
# ==============================
def get_mappings():
    df = pd.read_csv("datasets/training_data_fixed.csv")
    encoder = LabelEncoder()
    df["prognosis_encoded"] = encoder.fit_transform(df["prognosis"])
    diseases_list = {i: name for i, name in enumerate(encoder.classes_)}
    symptoms = df.columns.drop(["prognosis", "prognosis_encoded"])
    symptoms_dict = {symptom: i for i, symptom in enumerate(symptoms)}
    return symptoms_dict, diseases_list, encoder

symptoms_dict, diseases_list, label_encoder = get_mappings()

# ==============================
# Deep Learning Models
# ==============================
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

# ==============================
# Hybrid Ensemble Class
# ==============================
class HybridDeepModel:
    def __init__(self, input_dim, num_classes):
        # Deep Learning models
        self.dl_models = {
            "dense": create_dense_model(input_dim, num_classes),
            "conv": create_conv_model(input_dim, num_classes),
            "attention": create_attention_model(input_dim, num_classes),
        }

        # Machine Learning models
        self.ml_models = {
            "logreg": LogisticRegression(max_iter=2000),
            "svm": SVC(probability=True),
            "nb": GaussianNB(),
            "dt": DecisionTreeClassifier(),
            "rf": RandomForestClassifier(n_estimators=150),
            "gb": GradientBoostingClassifier(),
            "ada": AdaBoostClassifier(),
            "knn": KNeighborsClassifier(),
            "mlp": MLPClassifier(max_iter=1000),
            "xgb": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss"),
        }

    def fit(self, X, y, epochs=25, batch_size=32):
        # Deep Learning
        print("\nTraining Dense Model...")
        self.dl_models["dense"].fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

        print("\nTraining Conv1D Model...")
        X_conv = np.expand_dims(X, axis=-1)
        self.dl_models["conv"].fit(X_conv, y, epochs=epochs, batch_size=batch_size, verbose=1)

        print("\nTraining Attention Model...")
        self.dl_models["attention"].fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

        # Machine Learning
        print("\nTraining ML Models...")
        for name, model in self.ml_models.items():
            print(f"  → {name.upper()}")
            model.fit(X, y)

    def predict(self, X):
        X_conv = np.expand_dims(X, axis=-1)
        preds = []

        # Deep learning predictions
        preds.append(self.dl_models["dense"].predict(X))
        preds.append(self.dl_models["conv"].predict(X_conv))
        preds.append(self.dl_models["attention"].predict(X))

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
