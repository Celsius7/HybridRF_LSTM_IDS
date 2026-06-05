# Hybrid IDS for RPL IoT Networks — Complete Project Guide

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Prerequisites & Environment Setup](#2-prerequisites--environment-setup)
3. [Dataset Acquisition](#3-dataset-acquisition)
4. [Project Structure](#4-project-structure)
5. [Step-by-Step Execution](#5-step-by-step-execution)
6. [Understanding the Code](#6-understanding-the-code)
7. [Results Interpretation](#7-results-interpretation)
8. [Proposed Improvements](#8-proposed-improvements)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Project Overview

This project implements a **Hybrid Intrusion Detection System (IDS)** for RPL-based IoT networks. It detects four routing attacks:

| Attack | Mechanism |
|---|---|
| **Black Hole** | Malicious node attracts traffic then drops all packets |
| **Flooding (DIS)** | Overwhelms network with DIS messages, exhausting resources |
| **DODAG Version Number (VNA)** | Triggers unnecessary DODAG rebuilds via fake version numbers |
| **Decreased Rank** | Node falsely advertises low rank to hijack routing paths |

**Models compared:**

- Machine Learning: Random Forest (RF), Decision Tree (DT), SGD, Gaussian Naïve Bayes (GNB)
- Deep Learning: FFNN, CNN, LSTM, Transformer

---

## 2. Prerequisites & Environment Setup

### 2.1 System Requirements

- Python 3.9 or higher
- 8 GB RAM minimum (16 GB recommended for full dataset)
- GPU optional but speeds up deep learning training significantly

### 2.2 Create a virtual environment

```bash
python -m venv ids_env
source ids_env/bin/activate        # Linux / macOS
ids_env\Scripts\activate           # Windows
```

### 2.3 Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
pip install tensorflow>=2.12
pip install jupyter notebook          # optional, for interactive exploration
```

Or install all at once:

```bash
pip install -r requirements.txt
```

**requirements.txt contents:**
```
numpy>=1.23
pandas>=1.5
matplotlib>=3.6
seaborn>=0.12
scikit-learn>=1.2
tensorflow>=2.12
jupyter
notebook
```

---

## 3. Dataset Acquisition

### 3.1 Download the real dataset

The paper uses the **ROUT-4-2023** dataset, published on IEEE DataPort:

```
https://ieee-dataport.org/documents/rout-4-2023-rpl-based-routing-attack-dataset-iot
```

You need a free IEEE account to download it.

### 3.2 Organize the CSV files

After downloading, place them in the `data/` folder:

```
hybrid_ids_rpl/
└── data/
    ├── blackhole.csv
    ├── dodag.csv
    ├── flooding.csv
    └── rank.csv
```

Expected sizes from the paper:

| File | Rows |
|---|---|
| blackhole.csv | 404,134 |
| dodag.csv | 468,060 |
| flooding.csv | 398,782 |
| rank.csv | 368,999 |

### 3.3 CSV column schema

Each CSV should contain these 17 columns:

```
time, source, destination, length, info,
transmission_rate_per_1000_ms, reception_rate_per_1000_ms,
transmission_average_per_sec, reception_average_per_sec,
transmission_count_per_sec, reception_count_per_sec,
transmission_total_duration_per_sec, reception_total_duration_per_sec,
dao, dis, dio, label
```

### 3.4 Without the real dataset

The code includes a `generate_synthetic_data()` function that mirrors the statistical properties described in the paper. Run the full pipeline right away with:

```bash
python main.py
```

The code auto-detects whether `./data/` exists and falls back to synthetic data automatically.

---

## 4. Project Structure

```
hybrid_ids_rpl/
├── main.py                  ← Full pipeline (this file)
├── GUIDE.md                 ← This guide
├── requirements.txt
├── data/                    ← Place real CSVs here
│   ├── blackhole.csv
│   ├── dodag.csv
│   ├── flooding.csv
│   └── rank.csv
└── outputs/
    ├── eda/                 ← EDA plots
    │   ├── 01_class_distribution.png
    │   ├── 02_feature_histograms.png
    │   ├── 03_boxplot_A/B/C/D.png
    │   ├── 04_correlation_heatmap.png
    │   ├── 05_packet_length_violin.png
    │   ├── 06_scatter_tx_rx_count.png
    │   └── 07_scatter_dio_dao.png
    ├── ml/                  ← ML results
    │   ├── cm_Random_Forest.png
    │   ├── cm_Decision_Tree.png
    │   ├── cm_SGD.png
    │   ├── cm_Gaussian_Naive_Bayes.png
    │   └── ml_comparison.png
    ├── dl/                  ← DL results
    │   ├── cm_FFNN/CNN/LSTM/Transformer.png
    │   ├── history_FFNN/CNN/LSTM/Transformer.png
    │   └── dl_comparison.png
    └── eval/
        ├── results_summary.csv
        └── final_f1_comparison.png
```

---

## 5. Step-by-Step Execution

### Step 1 — Clone / set up the project

```bash
mkdir hybrid_ids_rpl && cd hybrid_ids_rpl
# Place main.py and requirements.txt here
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — (Optional) Place real dataset CSVs in ./data/

Skip if you want to run with synthetic data first.

### Step 4 — Run the full pipeline

```bash
python main.py
```

This runs sequentially:
1. Data loading or synthetic generation
2. EDA and visualization (saves 7+ plots)
3. Data pre-processing (scaling, encoding, train/test split)
4. Training 4 ML models with confusion matrices
5. Training 4 DL architectures with training curves
6. Final comparison chart and CSV report

Expected total runtime:
- Synthetic data + CPU only: ~15–30 minutes (DL dominates)
- Real data + GPU: ~45–90 minutes

### Step 5 — Inspect results

```bash
# View results summary
cat outputs/eval/results_summary.csv

# Open plots (Linux)
eog outputs/eval/final_f1_comparison.png

# Or open the outputs/ folder in your file manager
```

### Step 6 — Run interactively with Jupyter (optional)

```bash
jupyter notebook
# Then paste sections of main.py into cells for interactive exploration
```

---

## 6. Understanding the Code

### 6.1 Data loading

```python
# With real data
df = load_real_data("data/")

# With synthetic data (auto-fallback)
df = generate_synthetic_data(n_per_class=80_000)
```

The four attack CSVs get a numeric `label` (0=Normal, 1=Blackhole, 2=Dodag, 3=Flooding, 4=Rank) and a string `category` column, then are concatenated into one DataFrame.

### 6.2 Pre-processing

```python
X_train, X_test, y_train, y_test, scaler, feat_cols = preprocess(df)
```

What happens internally:
- Features extracted: 16 numerical columns
- `StandardScaler` applied (zero mean, unit variance)
- `LabelEncoder` used for the target (already integers here)
- `train_test_split` with `stratify=y` and `test_size=0.20`

### 6.3 ML training

```python
ml_results = train_ml_models(X_train, X_test, y_train, y_test)
```

Each classifier is trained with `clf.fit()`, predictions made with `clf.predict()`, then accuracy / precision / recall / F1 computed via sklearn.

### 6.4 DL training

```python
dl_results = train_dl_models(X_train, X_test, y_train, y_test)
```

FFNN uses flat 2-D input `(samples, features)`.  
CNN, LSTM, Transformer need 3-D input `(samples, features, 1)` — the reshape is handled automatically.

All DL models use:
- **Optimizer**: Adam
- **Loss**: sparse_categorical_crossentropy (multi-class, integer labels)
- **Metric**: accuracy
- **Early stopping**: patience=5, restore best weights

### 6.5 Switching to real data

In `main.py` at the bottom, the pipeline auto-detects `./data/`. If your CSVs have different column names, update `FEATURE_COLS` and the `load_real_data()` mapping at the top of the file.

---

## 7. Results Interpretation

### Expected results from the paper

| Model | Accuracy | F1-Score | Notes |
|---|---|---|---|
| Random Forest | **0.99** | **0.99** | Best ML model |
| Decision Tree | 0.99 | 0.99 | Near-identical to RF |
| SGD | 0.75 | ~0.70 | Struggles with Rank class |
| Gaussian NB | 0.52 | ~0.50 | Weakest ML model |
| FFNN | 0.87 | ~0.87 | Struggles with Blackhole |
| CNN | 0.92 | ~0.92 | Good overall |
| LSTM | **0.98** | **0.98** | Near-perfect DL |
| Transformer | **0.98** | **0.97** | Fastest DL (16.8 min / 5 epochs) |

### Reading confusion matrices

- **Diagonal** = correct predictions (want these high)
- **Off-diagonal** = misclassifications (want these near zero)
- A large off-diagonal value means the model confuses those two classes

### Reading training curves

- Train and val curves should converge (not diverge — that indicates overfitting)
- Early flattening means the model converged early (good for Transformers at 5 epochs)

---

## 8. Proposed Improvements

Below are concrete improvements beyond what the paper implements, in order of impact.

---

### Improvement 1 — Handle class imbalance explicitly

**Problem:** Normal traffic is ~4× more frequent than any attack class.  
**Solution:** Use SMOTE oversampling or class weighting.

```python
from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

# OR — pass class_weight to sklearn models:
clf = RandomForestClassifier(class_weight="balanced", n_estimators=100)
```

**Expected gain:** +2–5% F1 on minority attack classes (especially Rank).

---

### Improvement 2 — Hyperparameter tuning

**Problem:** The paper uses default/manually-chosen hyperparameters.  
**Solution:** Automated search.

```python
from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "n_estimators":   [100, 200, 500],
    "max_depth":      [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "max_features":   ["sqrt", "log2"]
}
search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_dist, n_iter=20, cv=5, scoring="f1_weighted",
    n_jobs=-1, random_state=42
)
search.fit(X_train, y_train)
print(search.best_params_)
```

For DL, use **Keras Tuner**:

```python
import keras_tuner as kt

def build_tunable_ffnn(hp):
    model = keras.Sequential([
        layers.Dense(hp.Int("units_1", 64, 512, step=64), activation="relu"),
        layers.Dropout(hp.Float("dropout_1", 0.1, 0.5, step=0.1)),
        layers.Dense(hp.Int("units_2", 32, 256, step=32), activation="relu"),
        layers.Dense(5, activation="softmax")
    ])
    model.compile(optimizer=keras.optimizers.Adam(
                      hp.Float("lr", 1e-4, 1e-2, sampling="log")),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

tuner = kt.RandomSearch(build_tunable_ffnn, objective="val_accuracy",
                         max_trials=20, directory="kt_results")
tuner.search(X_train, y_train, epochs=20, validation_split=0.1)
```

---

### Improvement 3 — Feature importance & selection

**Problem:** All 16 features are used; some may add noise.  
**Solution:** Use RF feature importance to drop low-signal features.

```python
rf_model = ml_results["Random Forest"]["model"]
importances = pd.Series(
    rf_model.feature_importances_,
    index=feat_cols
).sort_values(ascending=False)

# Plot
importances.plot(kind="barh", figsize=(8, 6), title="Feature Importances")
plt.tight_layout(); plt.savefig("outputs/eval/feature_importance.png", dpi=120)

# Keep only top-N features
top_n = 10
top_feats = importances.head(top_n).index.tolist()
X_train_sel = pd.DataFrame(X_train, columns=feat_cols)[top_feats].values
X_test_sel  = pd.DataFrame(X_test,  columns=feat_cols)[top_feats].values
```

---

### Improvement 4 — Cross-validation instead of single split

**Problem:** A single 80/20 split can produce lucky/unlucky results.  
**Solution:** Stratified K-Fold cross-validation.

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    X_scaled, y, cv=skf,
    scoring=["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
    n_jobs=-1
)
for metric, vals in cv_results.items():
    if metric.startswith("test_"):
        print(f"{metric}: {vals.mean():.4f} ± {vals.std():.4f}")
```

---

### Improvement 5 — Ensemble / stacking of ML and DL

**Problem:** The paper treats ML and DL separately.  
**Solution:** Stack predictions from multiple models using a meta-learner.

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

estimators = [
    ("rf",  RandomForestClassifier(n_estimators=100, random_state=42)),
    ("dt",  DecisionTreeClassifier(random_state=42)),
]
stack = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=500),
    cv=5, n_jobs=-1
)
stack.fit(X_train, y_train)
```

For DL+ML stacking, collect softmax probabilities from each DL model and feed them as features to a Random Forest meta-learner.

---

### Improvement 6 — Real-time streaming detection

**Problem:** The paper is batch-oriented (offline evaluation only).  
**Solution:** Wrap the trained model in a streaming inference loop.

```python
import queue, threading

def stream_predict(model, scaler, feat_cols, packet_queue: queue.Queue):
    """Continuously reads packets from a queue and classifies them."""
    ATTACK_NAMES = {0:"Normal",1:"Blackhole",2:"Dodag",3:"Flooding",4:"Rank"}
    while True:
        packet = packet_queue.get()          # dict with feature values
        if packet is None:
            break
        x = np.array([[packet[f] for f in feat_cols]], dtype=np.float32)
        x_scaled = scaler.transform(x)
        pred = model.predict(x_scaled)[0]
        label = ATTACK_NAMES.get(int(pred), "Unknown")
        if label != "Normal":
            print(f"[ALERT] Attack detected: {label} | Packet: {packet}")
        packet_queue.task_done()
```

---

### Improvement 7 — Federated Learning for privacy-preserving IDS

**Problem:** Training on centralised data is not always feasible in IoT.  
**Solution:** Use TensorFlow Federated or Flower framework.

```python
# pip install flwr
import flwr as fl
import tensorflow as tf

def get_client_model():
    return build_ffnn()   # from main.py

class IDSClient(fl.client.NumPyClient):
    def __init__(self, X_train, y_train, X_test, y_test):
        self.model = get_client_model()
        self.model.compile("adam", "sparse_categorical_crossentropy",
                           metrics=["accuracy"])
        self.X_train, self.y_train = X_train, y_train
        self.X_test,  self.y_test  = X_test,  y_test

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(self.X_train, self.y_train, epochs=3, batch_size=256, verbose=0)
        return self.model.get_weights(), len(self.X_train), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, acc = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        return loss, len(self.X_test), {"accuracy": acc}

# Start: fl.client.start_numpy_client(server_address="localhost:8080",
#                                      client=IDSClient(...))
```

---

### Improvement 8 — Explainability with SHAP

**Problem:** The paper gives no explanation of *why* a prediction was made.  
**Solution:** Add SHAP (SHapley Additive exPlanations) for interpretability.

```python
# pip install shap
import shap

rf_model = ml_results["Random Forest"]["model"]
explainer  = shap.TreeExplainer(rf_model)
shap_vals  = explainer.shap_values(X_test[:500])

# Summary plot for class 1 (Blackhole)
shap.summary_plot(shap_vals[1], X_test[:500],
                  feature_names=feat_cols,
                  show=False)
plt.tight_layout()
plt.savefig("outputs/eval/shap_summary.png", dpi=120)
plt.close()
```

---

### Improvement 9 — Adversarial robustness testing

**Problem:** The paper does not test whether the IDS can be evaded.  
**Solution:** Generate adversarial examples using the Foolbox or ART library.

```python
# pip install adversarial-robustness-toolbox
from art.attacks.evasion import FastGradientMethod
from art.estimators.classification import KerasClassifier

classifier = KerasClassifier(
    model=dl_results["Transformer"]["model"],
    clip_values=(0, 1), use_logits=False
)
attack = FastGradientMethod(estimator=classifier, eps=0.05)
X_adv  = attack.generate(X_test_3d[:1000])

y_adv_pred = np.argmax(dl_results["Transformer"]["model"].predict(X_adv), axis=1)
adv_acc = accuracy_score(y_test[:1000], y_adv_pred)
print(f"Accuracy under FGSM attack: {adv_acc:.4f}")
```

---

### Improvement 10 — Deployment as a REST API

**Problem:** A trained model sitting in a file is not operationally useful.  
**Solution:** Deploy with FastAPI for integration into IoT gateways.

```python
# pip install fastapi uvicorn joblib
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np

app = FastAPI(title="RPL IDS API")

# Save artifacts once after training:
# joblib.dump(ml_results["Random Forest"]["model"], "outputs/rf_model.pkl")
# joblib.dump(scaler, "outputs/scaler.pkl")

rf    = joblib.load("outputs/rf_model.pkl")
sc    = joblib.load("outputs/scaler.pkl")

ATTACK_NAMES = {0:"Normal",1:"Blackhole",2:"Dodag",3:"Flooding",4:"Rank"}

class Packet(BaseModel):
    time: float; source: float; destination: float; length: float
    info: float; transmission_rate_per_1000_ms: float
    reception_rate_per_1000_ms: float; transmission_average_per_sec: float
    reception_average_per_sec: float; transmission_count_per_sec: float
    reception_count_per_sec: float; transmission_total_duration_per_sec: float
    reception_total_duration_per_sec: float; dao: float; dis: float; dio: float

@app.post("/predict")
def predict(packet: Packet):
    x = np.array([[getattr(packet, f) for f in packet.dict()]], dtype=np.float32)
    x_scaled = sc.transform(x)
    pred  = int(rf.predict(x_scaled)[0])
    proba = rf.predict_proba(x_scaled)[0].tolist()
    return {"prediction": ATTACK_NAMES[pred],
            "label": pred,
            "probabilities": {ATTACK_NAMES[i]: round(p, 4)
                              for i, p in enumerate(proba)}}

# Run with: uvicorn api:app --reload --port 8000
# Test with: curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{...}'
```

---

## 9. Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow>=2.12` |
| OOM on large dataset | Reduce `batch_size` in DL training, or use `n_per_class=20_000` in synthetic gen |
| Slow training (no GPU) | Set `epochs=5` for LSTM/CNN for a quick test run |
| All predictions are "Normal" | Check for class imbalance — apply `class_weight="balanced"` |
| CSV column mismatch | Update `FEATURE_COLS` list and `load_real_data()` column mapping |
| Low Transformer accuracy | Increase epochs from 5 to 15–20 with EarlyStopping |
| SHAP takes too long | Reduce the sample to 100–200 rows: `shap_vals = explainer(X_test[:100])` |
