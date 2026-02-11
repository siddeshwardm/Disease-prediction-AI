# Symptoms-Based Disease Prediction Using Hybrid Deep Learning

An AI-powered web application that predicts diseases from user-selected symptoms using an **8-model hybrid ensemble** combining Deep Learning and classical Machine Learning.

> **Academic Project** — Dept. of ISE, DSCE (AY 2025-26)

---

## Highlights

| Metric | Target |
|--------|--------|
| Accuracy | ≥ 99% |
| F1-Score | ≥ 0.95 |
| Precision | ≥ 0.96 |
| Inference Latency | < 1 sec |

- **773 diseases** · **377 symptoms** · **246,945 training samples**
- 3 Deep Learning models + 5 ML classifiers
- Memory-optimised training (sequential DL training with weight saving)
- Responsive dark-themed web UI with searchable symptom picker

---

## Architecture

```
Symptoms Vector
      │
      ├─── Dense NN (256 → 128)
      ├─── Conv1D (64 filters)
      ├─── Attention Network
      ├─── Logistic Regression
      ├─── Naive Bayes
      ├─── Decision Tree
      ├─── Random Forest (100 trees)
      └─── XGBoost
              │
        Probability Averaging
              │
        Predicted Disease
```

---

## Project Structure

```
symptoms-based-disease-prediction/
│
├── app.py                  # Flask web application (entry point)
├── requirements.txt        # Pinned Python dependencies
├── README.md
├── .gitignore
│
├── src/                    # Core source package
│   ├── __init__.py
│   ├── data.py             # Dataset loading, label encoding, mappings
│   └── model.py            # DL architectures + HybridDeepModel ensemble
│
├── scripts/                # CLI utilities
│   ├── __init__.py
│   ├── train.py            # Train the ensemble model
│   └── evaluate.py         # Evaluate model on test split
│
├── data/                   # Dataset (not tracked in git)
│   └── Final_Augmented_dataset_Diseases_and_Symptoms.csv
│
├── models/                 # Trained artifacts (not tracked in git)
│   ├── ensemble_model_augmented.joblib
│   └── dl_weights/
│       ├── dense.weights.h5
│       ├── conv.weights.h5
│       └── attention.weights.h5
│
├── templates/
│   └── index.html          # Jinja2 UI template
│
├── static/
│   └── css/
│       └── style.css       # Dark-themed responsive CSS
│
└── docs/                   # Reports, diagrams, presentations
    ├── final report mjor.pdf
    ├── major ppt.pptx
    ├── architecuturediagram.png
    ├── activity diagram.png
    ├── dataflow diagram.png
    ├── sequence diagram.png
    └── usecase diagram.png
```

---

## Quick Start

### Prerequisites

- Python 3.10
- pip
- (Optional) AMD GPU with DirectML support

### 1. Clone & Setup

```bash
git clone https://github.com/shreenivas-nayakawadi/symptoms-based-disease-prediction.git
cd symptoms-based-disease-prediction

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Add Dataset

Place `Final_Augmented_dataset_Diseases_and_Symptoms.csv` inside the `data/` directory.

### 3. Train the Model

```bash
python -m scripts.train
```

Training runs 3 DL models sequentially (to fit in limited VRAM) followed by 5 ML classifiers. Expect **~30-40 min** on a low-end GPU or CPU.

### 4. Run the Web App

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

### 5. Evaluate (Optional)

```bash
python -m scripts.evaluate
```

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10 |
| Deep Learning | TensorFlow 2.10, Keras |
| Machine Learning | scikit-learn 1.7, XGBoost 3.1 |
| Web Framework | Flask 3.1 |
| Data Processing | Pandas, NumPy |
| Serialisation | Joblib, H5 weight files |
| GPU Acceleration | TensorFlow-DirectML (AMD) |

---

## How It Works

1. **Data Loading** — The CSV dataset is loaded and label-encoded via `src/data.py`.
2. **Training** — `scripts/train.py` trains 3 DL models one at a time (memory-safe), then 5 ML models on a stratified sample.
3. **Prediction** — The user selects symptoms on the web UI → a binary vector is built → all 8 models output class probabilities → averaged → argmax gives the predicted disease.

---

## Web UI Sections

| Section | Description |
|---------|-------------|
| **Predict** | Searchable multi-select symptom picker with Choices.js, loading spinner, result card with disclaimer |
| **Dataset Info** | Filterable list of all 773 diseases and 377 symptoms, model architecture cards, stats dashboard |
| **About Us** | Project overview, objectives, performance targets, future enhancements, academic details |

---

## Future Enhancements

- **NLP Integration** — Accept free-text symptom descriptions using BERT/GPT-based encoders *(in progress)*
- **Multimodal Diagnostics** — Incorporate X-rays, ECGs for cross-validation
- **IoT Integration** — Real-time wearable sensor data ingestion
- **Expanded Disease Catalogue** — Rare and region-specific diseases

---

## License

This project is developed for academic purposes at DSCE, Dept. of ISE.

---

## Disclaimer

This system is for **educational purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.
