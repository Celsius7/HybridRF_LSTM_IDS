"""
=============================================================================
Hybrid Intrusion Detection System for RPL IoT Networks
Based on: Shahid et al., IEEE Access 2024
=============================================================================
Full pipeline:
  1. Data Loading & Integration
  2. Exploratory Data Analysis (EDA)
  3. Pre-processing
  4. Machine Learning Models (RF, DT, SGD, GNB)
  5. Deep Learning Models (FFNN, CNN, LSTM, Transformer)
  6. Evaluation & Comparison
=============================================================================
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Output directories ────────────────────────────────────────────────────────
os.makedirs("outputs/eda",  exist_ok=True)
os.makedirs("outputs/ml",   exist_ok=True)
os.makedirs("outputs/dl",   exist_ok=True)
os.makedirs("outputs/eval", exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =============================================================================
# 1. DATA LOADING
# =============================================================================

FEATURE_COLS = [
    "time", "source", "destination", "length", "info",
    "transmission_rate_per_1000_ms", "reception_rate_per_1000_ms",
    "transmission_average_per_sec", "reception_average_per_sec",
    "transmission_count_per_sec", "reception_count_per_sec",
    "transmission_total_duration_per_sec", "reception_total_duration_per_sec",
    "dao", "dis", "dio", "label"
]

ATTACK_NAMES = {
    0: "Normal",
    1: "Blackhole",
    2: "Dodag",
    3: "Flooding",
    4: "Rank"
}


def generate_synthetic_data(n_per_class: int = 80000, seed: int = SEED) -> pd.DataFrame:
    """
    Generate synthetic data that mirrors the statistical properties of
    ROUT-4-2023 when the real dataset is not available locally.
    Replace this function with actual CSV loading once you have the dataset.
    """
    rng = np.random.default_rng(seed)
    frames = []

    # ── Normal traffic ────────────────────────────────────────────────────────
    n = n_per_class
    normal = pd.DataFrame({
        "time":                           rng.uniform(0, 5000, n),
        "source":                         rng.integers(1, 20, n).astype(float),
        "destination":                    rng.integers(1, 20, n).astype(float),
        "length":                         rng.choice([0.2, 0.4, 0.6], n, p=[0.3, 0.4, 0.3]),
        "info":                           rng.uniform(0.0, 0.5, n),
        "transmission_rate_per_1000_ms":  rng.uniform(0.2, 0.6, n),
        "reception_rate_per_1000_ms":     rng.uniform(0.2, 0.6, n),
        "transmission_average_per_sec":   rng.uniform(0.1, 0.5, n),
        "reception_average_per_sec":      rng.uniform(0.1, 0.5, n),
        "transmission_count_per_sec":     rng.uniform(0.1, 0.6, n),
        "reception_count_per_sec":        rng.uniform(0.1, 0.6, n),
        "transmission_total_duration_per_sec": rng.uniform(0.0, 0.4, n),
        "reception_total_duration_per_sec":    rng.uniform(0.0, 0.4, n),
        "dao":  rng.uniform(0.0, 0.2, n),
        "dis":  rng.uniform(0.0, 0.05, n),
        "dio":  rng.uniform(0.1, 0.5, n),
        "label": 0,
        "category": "Normal"
    })

    # ── Blackhole attack ─────────────────────────────────────────────────────
    bh = pd.DataFrame({
        "time":                           rng.uniform(0, 5000, n),
        "source":                         rng.integers(1, 5, n).astype(float),   # concentrated
        "destination":                    rng.integers(1, 20, n).astype(float),
        "length":                         rng.choice([0.2, 0.8, 1.0], n, p=[0.1, 0.5, 0.4]),
        "info":                           rng.uniform(0.4, 1.0, n),
        "transmission_rate_per_1000_ms":  rng.uniform(0.6, 1.0, n),
        "reception_rate_per_1000_ms":     rng.uniform(0.0, 0.2, n),             # low reception
        "transmission_average_per_sec":   rng.uniform(0.5, 1.0, n),
        "reception_average_per_sec":      rng.uniform(0.0, 0.1, n),
        "transmission_count_per_sec":     rng.uniform(0.6, 1.0, n),
        "reception_count_per_sec":        rng.uniform(0.0, 0.1, n),
        "transmission_total_duration_per_sec": rng.uniform(0.5, 1.0, n),
        "reception_total_duration_per_sec":    rng.uniform(0.0, 0.1, n),
        "dao":  rng.uniform(0.0, 0.1, n),
        "dis":  rng.uniform(0.0, 0.1, n),
        "dio":  rng.uniform(0.6, 1.0, n),
        "label": 1,
        "category": "Blackhole"
    })

    # ── DODAG Version Number attack ───────────────────────────────────────────
    dodag = pd.DataFrame({
        "time":                           rng.uniform(0, 5000, n),
        "source":                         rng.integers(1, 20, n).astype(float),
        "destination":                    rng.integers(1, 20, n).astype(float),
        "length":                         rng.choice([0.4, 0.6, 0.8], n, p=[0.3, 0.4, 0.3]),
        "info":                           rng.uniform(0.5, 1.0, n),
        "transmission_rate_per_1000_ms":  rng.uniform(0.5, 0.9, n),
        "reception_rate_per_1000_ms":     rng.uniform(0.4, 0.8, n),
        "transmission_average_per_sec":   rng.uniform(0.4, 0.9, n),
        "reception_average_per_sec":      rng.uniform(0.3, 0.8, n),
        "transmission_count_per_sec":     rng.uniform(0.5, 1.0, n),
        "reception_count_per_sec":        rng.uniform(0.4, 0.9, n),
        "transmission_total_duration_per_sec": rng.uniform(0.4, 0.9, n),
        "reception_total_duration_per_sec":    rng.uniform(0.3, 0.8, n),
        "dao":  rng.uniform(0.4, 1.0, n),   # high DAO (rebuilds)
        "dis":  rng.uniform(0.1, 0.5, n),
        "dio":  rng.uniform(0.5, 1.0, n),   # high DIO
        "label": 2,
        "category": "Dodag"
    })

    # ── Flooding attack ───────────────────────────────────────────────────────
    flood = pd.DataFrame({
        "time":                           rng.uniform(0, 5000, n),
        "source":                         rng.integers(1, 20, n).astype(float),
        "destination":                    rng.integers(1, 20, n).astype(float),
        "length":                         rng.choice([0.2, 0.4], n, p=[0.5, 0.5]),
        "info":                           rng.uniform(0.0, 0.3, n),
        "transmission_rate_per_1000_ms":  rng.uniform(0.7, 1.0, n),
        "reception_rate_per_1000_ms":     rng.uniform(0.7, 1.0, n),
        "transmission_average_per_sec":   rng.uniform(0.7, 1.0, n),
        "reception_average_per_sec":      rng.uniform(0.7, 1.0, n),
        "transmission_count_per_sec":     rng.uniform(0.8, 1.0, n),
        "reception_count_per_sec":        rng.uniform(0.8, 1.0, n),
        "transmission_total_duration_per_sec": rng.uniform(0.7, 1.0, n),
        "reception_total_duration_per_sec":    rng.uniform(0.7, 1.0, n),
        "dao":  rng.uniform(0.0, 0.1, n),
        "dis":  rng.uniform(0.6, 1.0, n),   # very high DIS (flooding)
        "dio":  rng.uniform(0.5, 1.0, n),
        "label": 3,
        "category": "Flooding"
    })

    # ── Decreased Rank attack ─────────────────────────────────────────────────
    rank = pd.DataFrame({
        "time":                           rng.uniform(0, 5000, n),
        "source":                         rng.integers(1, 10, n).astype(float),
        "destination":                    rng.integers(1, 20, n).astype(float),
        "length":                         rng.choice([0.4, 0.6, 0.8, 1.0], n, p=[0.2, 0.3, 0.3, 0.2]),
        "info":                           rng.uniform(0.3, 0.8, n),
        "transmission_rate_per_1000_ms":  rng.uniform(0.4, 0.8, n),
        "reception_rate_per_1000_ms":     rng.uniform(0.3, 0.7, n),
        "transmission_average_per_sec":   rng.uniform(0.3, 0.7, n),
        "reception_average_per_sec":      rng.uniform(0.3, 0.7, n),
        "transmission_count_per_sec":     rng.uniform(0.4, 0.8, n),
        "reception_count_per_sec":        rng.uniform(0.3, 0.7, n),
        "transmission_total_duration_per_sec": rng.uniform(0.3, 0.7, n),
        "reception_total_duration_per_sec":    rng.uniform(0.3, 0.7, n),
        "dao":  rng.uniform(0.2, 0.6, n),
        "dis":  rng.uniform(0.1, 0.4, n),
        "dio":  rng.uniform(0.3, 0.8, n),
        "label": 4,
        "category": "Rank"
    })

    df = pd.concat([normal, bh, dodag, flood, rank], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"[DATA] Generated synthetic dataset: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def load_real_data(data_dir: str = "data") -> pd.DataFrame:
    mapping = {
        "blackhole.csv": (1, "Blackhole"),
        "dodag.csv":     (2, "Dodag"),
        "flooding.csv":  (3, "Flooding"),
        "rank.csv":      (4, "Rank"),
    }
    frames = []
    for fname, (lbl, cat) in mapping.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        
        df = pd.read_csv(path)
        
        # FIX: Explicitly set the columns for every row in this dataframe
        df["label"] = lbl
        df["category"] = cat 
        
        frames.append(df)
        print(f"  Loaded {fname}: {len(df):,} rows")

    # Repeat for normal traffic
    normal_path = os.path.join(data_dir, "normal.csv")
    if os.path.exists(normal_path):
        df = pd.read_csv(normal_path)
        df["label"] = 0
        df["category"] = "Normal"
        frames.append(df)
        print(f"  Loaded normal.csv: {len(df):,} rows")

    combined = pd.concat(frames, ignore_index=True)
    return combined


# =============================================================================
# 2. EDA
# =============================================================================

def run_eda(df: pd.DataFrame) -> None:
    print("\n[EDA] Running Exploratory Data Analysis …")
    feat_cols = [c for c in FEATURE_COLS if c != "label"]

    # ── 2a. Class distribution ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["Normal", "Blackhole", "Dodag", "Flooding", "Rank"]
    counts = df["category"].value_counts().reindex(order)
    bars = ax.bar(order, counts.values,
                  color=["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2"])
    ax.set_title("Distribution of Network Records by Attack Type", fontsize=13)
    ax.set_xlabel("Category"); ax.set_ylabel("Count")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height()*1.01,
                f"{int(b.get_height()):,}", ha="center", fontsize=9)
    plt.tight_layout(); plt.savefig("outputs/eda/01_class_distribution.png", dpi=120)
    plt.close()

    # ── 2b. Feature frequency histograms ─────────────────────────────────────
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    for ax, col in zip(axes.flat, feat_cols):
        ax.hist(df[col], bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.set_title(col, fontsize=8); ax.set_xlabel(""); ax.set_ylabel("Freq")
    for ax in axes.flat[len(feat_cols):]:
        ax.set_visible(False)
    plt.suptitle("Frequency Distribution of Network Features", fontsize=13, y=1.01)
    plt.tight_layout(); plt.savefig("outputs/eda/02_feature_histograms.png", dpi=120)
    plt.close()

    # ── 2c. Boxplots (outlier / quartile analysis) ────────────────────────────
    for chunk_idx, chunk in enumerate(
        [feat_cols[:4], feat_cols[4:8], feat_cols[8:12], feat_cols[12:]]
    ):
        fig, axes = plt.subplots(1, len(chunk), figsize=(4*len(chunk), 5))
        if len(chunk) == 1:
            axes = [axes]
        for ax, col in zip(axes, chunk):
            ax.boxplot(df[col].dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor="#4C72B0", alpha=0.7))
            ax.set_title(col, fontsize=9)
        plt.suptitle(f"Outlier & Quartile Analysis ({chr(65+chunk_idx)})", fontsize=11)
        plt.tight_layout()
        plt.savefig(f"outputs/eda/03_boxplot_{chr(65+chunk_idx)}.png", dpi=120)
        plt.close()

    # ── 2d. Correlation heatmap ───────────────────────────────────────────────
    corr_cols = feat_cols + ["label"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.zeros_like(corr, dtype=bool)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.4, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout(); plt.savefig("outputs/eda/04_correlation_heatmap.png", dpi=120)
    plt.close()

    # ── 2e. Packet length violin plot ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    parts = ax.violinplot(
        [df.loc[df["label"]==0, "length"].values,
         df.loc[df["label"]!=0, "length"].values],
        positions=[0, 1], showmedians=True
    )
    for pc in parts["bodies"]:
        pc.set_facecolor("#4C72B0"); pc.set_alpha(0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Non-Attack (0)", "Attack (1)"])
    ax.set_title("Packet Length Distribution: Attack vs Non-Attack", fontsize=12)
    ax.set_ylabel("Length")
    plt.tight_layout(); plt.savefig("outputs/eda/05_packet_length_violin.png", dpi=120)
    plt.close()

    # ── 2f. Scatter: Transmission vs Reception count ─────────────────────────
    sample = df.groupby("category", group_keys=False).apply(
        lambda x: x.sample(min(1000, len(x)), random_state=SEED)
    )
    palette = {"Normal":"#4C72B0","Blackhole":"#DD8452",
               "Dodag":"#55A868","Flooding":"#C44E52","Rank":"#8172B2"}

    fig, ax = plt.subplots(figsize=(9, 6))
    for cat, grp in sample.groupby("category"):
        ax.scatter(grp["transmission_count_per_sec"],
                   grp["reception_count_per_sec"],
                   label=cat, alpha=0.5, s=12, color=palette[cat])
    ax.set_xlabel("Transmission Count / sec"); ax.set_ylabel("Reception Count / sec")
    ax.set_title("Transmission vs Reception Counts by Attack Type", fontsize=12)
    ax.legend(markerscale=2, fontsize=9)
    plt.tight_layout(); plt.savefig("outputs/eda/06_scatter_tx_rx_count.png", dpi=120)
    plt.close()

    # ── 2g. DIO vs DAO scatter ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    for cat, grp in sample.groupby("category"):
        ax.scatter(grp["dio"], grp["dao"],
                   label=cat, alpha=0.5, s=12, color=palette[cat])
    ax.set_xlabel("DIO Count"); ax.set_ylabel("DAO Count")
    ax.set_title("DIO vs DAO Count by Attack Type", fontsize=12)
    ax.legend(markerscale=2, fontsize=9)
    plt.tight_layout(); plt.savefig("outputs/eda/07_scatter_dio_dao.png", dpi=120)
    plt.close()

    print("[EDA] All plots saved to outputs/eda/")


# =============================================================================
# 3. PRE-PROCESSING
# =============================================================================

def preprocess(df: pd.DataFrame):
    feat_cols = [c for c in FEATURE_COLS if c != "label"]

    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"[PREP] Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, feat_cols


# =============================================================================
# 4. MACHINE LEARNING MODELS
# =============================================================================

def train_ml_models(X_train, X_test, y_train, y_test):
    print("\n[ML] Training Machine Learning models …")
    target_names = list(ATTACK_NAMES.values())

    models = {
        "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Decision Tree":          DecisionTreeClassifier(random_state=SEED),
        "SGD":                    SGDClassifier(random_state=SEED, max_iter=1000),
        "Gaussian Naive Bayes":   GaussianNB(),
    }

    results = {}
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = clf.predict(X_test)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results[name] = {"accuracy": acc, "precision": prec,
                         "recall": rec, "f1": f1, "train_time": train_time,
                         "model": clf, "y_pred": y_pred}

        print(f"  {name:<25}  Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  "
              f"F1={f1:.4f}  Time={train_time:.2f}s")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_title(f"Confusion Matrix – {name}", fontsize=12)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.tight_layout()
        safe = name.replace(" ", "_")
        plt.savefig(f"outputs/ml/cm_{safe}.png", dpi=120)
        plt.close()

    # Radar / bar comparison chart
    _plot_ml_comparison(results)
    return results


def _plot_ml_comparison(results: dict) -> None:
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors  = ["#4C72B0","#DD8452","#55A868","#C44E52"]

    x = np.arange(len(names)); w = 0.18
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (m, lbl, c) in enumerate(zip(metrics, labels, colors)):
        vals = [results[n][m] for n in names]
        ax.bar(x + i*w, vals, w, label=lbl, color=c, alpha=0.85)
    ax.set_xticks(x + 1.5*w); ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score"); ax.legend()
    ax.set_title("Machine Learning Model Comparison", fontsize=13)
    for bar_group_start in range(len(names)):
        for j, m in enumerate(metrics):
            v = results[names[bar_group_start]][m]
            ax.text(bar_group_start + j*w, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig("outputs/ml/ml_comparison.png", dpi=120)
    plt.close()


# =============================================================================
# 5. DEEP LEARNING MODELS
# =============================================================================

N_CLASSES  = 5
N_FEATURES = 16


def build_ffnn(input_dim: int = N_FEATURES, n_classes: int = N_CLASSES) -> keras.Model:
    """Feed-Forward Neural Network with dropout."""
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="FFNN")


def build_cnn(input_dim: int = N_FEATURES, n_classes: int = N_CLASSES) -> keras.Model:
    """1-D Convolutional Neural Network."""
    inp = keras.Input(shape=(input_dim, 1))
    x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(32, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="CNN")


def build_lstm(input_dim: int = N_FEATURES, n_classes: int = N_CLASSES) -> keras.Model:
    """LSTM for temporal dependency capture."""
    inp = keras.Input(shape=(input_dim, 1))
    x = layers.LSTM(128, return_sequences=False)(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="LSTM")


def build_transformer(input_dim: int = N_FEATURES, n_classes: int = N_CLASSES,
                       num_heads: int = 2, key_dim: int = 2) -> keras.Model:
    """Transformer with Multi-Head Attention."""
    inp = keras.Input(shape=(input_dim, 1))
    # Multi-Head Attention
    attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(inp, inp)
    x = layers.LayerNormalization(epsilon=1e-6)(attn_out + inp)
    x = layers.Dropout(0.1)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="Transformer")


def train_dl_models(X_train, X_test, y_train, y_test):
    print("\n[DL] Training Deep Learning models …")

    # Reshape for CNN / LSTM / Transformer  →  (samples, features, 1)
    X_train_3d = X_train[..., np.newaxis]
    X_test_3d  = X_test[..., np.newaxis]

    configs = {
        "FFNN":        (build_ffnn(),        50,  X_train,    X_test),
        "CNN":         (build_cnn(),         50,  X_train_3d, X_test_3d),
        "LSTM":        (build_lstm(),        25,  X_train_3d, X_test_3d),
        "Transformer": (build_transformer(), 5,   X_train_3d, X_test_3d),
    }

    results = {}
    for name, (model, epochs, Xtr, Xte) in configs.items():
        print(f"\n  ── {name} ({epochs} epochs) ──")
        model.compile(optimizer="adam",
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        model.summary(print_fn=lambda s: None)   # suppress verbose output

        t0 = time.time()
        history = model.fit(
            Xtr, y_train,
            epochs=epochs, batch_size=256,
            validation_split=0.1,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
            ]
        )
        total_time = (time.time() - t0) / 60   # minutes

        y_pred_prob = model.predict(Xte, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        avg_epoch = (total_time * 60) / epochs  # seconds per epoch

        results[name] = {"accuracy": acc, "precision": prec, "recall": rec,
                         "f1": f1, "total_time_min": total_time,
                         "avg_epoch_sec": avg_epoch, "history": history,
                         "model": model, "y_pred": y_pred}

        print(f"  {name}  Acc={acc:.4f}  F1={f1:.4f}  "
              f"Total={total_time:.2f}min  AvgEpoch={avg_epoch:.1f}s")

        # Training curves
        _plot_training_history(history, name, epochs)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        target_names = list(ATTACK_NAMES.values())
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                    xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_title(f"Confusion Matrix – {name}", fontsize=12)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.tight_layout()
        plt.savefig(f"outputs/dl/cm_{name}.png", dpi=120)
        plt.close()

    _plot_dl_comparison(results)
    return results


def _plot_training_history(history, name: str, epochs: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title(f"{name} – Accuracy"); ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy"); ax1.legend()

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title(f"{name} – Loss"); ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss"); ax2.legend()

    plt.suptitle(f"Training History – {name}", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"outputs/dl/history_{name}.png", dpi=120)
    plt.close()


def _plot_dl_comparison(results: dict) -> None:
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors  = ["#4C72B0","#DD8452","#55A868","#C44E52"]

    x = np.arange(len(names)); w = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    for i, (m, lbl, c) in enumerate(zip(metrics, labels, colors)):
        vals = [results[n][m] for n in names]
        ax.bar(x + i*w, vals, w, label=lbl, color=c, alpha=0.85)
    ax.set_xticks(x + 1.5*w); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score"); ax.legend()
    ax.set_title("Deep Learning Metric Comparison", fontsize=12)

    ax = axes[1]
    t_vals = [results[n]["total_time_min"] for n in names]
    bars = ax.bar(names, t_vals, color="#8172B2", alpha=0.85)
    ax.set_ylabel("Total Training Time (min)")
    ax.set_title("Deep Learning Training Time", fontsize=12)
    for b, v in zip(bars, t_vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height()*1.01,
                f"{v:.2f}m", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("outputs/dl/dl_comparison.png", dpi=120)
    plt.close()


# =============================================================================
# 6. FINAL EVALUATION & REPORTING
# =============================================================================

def final_report(ml_results: dict, dl_results: dict) -> None:
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)

    rows = []
    for name, r in ml_results.items():
        rows.append({
            "Model": name, "Type": "ML",
            "Accuracy": r["accuracy"], "Precision": r["precision"],
            "Recall": r["recall"], "F1-Score": r["f1"],
            "Train Time": f"{r['train_time']:.2f}s"
        })
    for name, r in dl_results.items():
        rows.append({
            "Model": name, "Type": "DL",
            "Accuracy": r["accuracy"], "Precision": r["precision"],
            "Recall": r["recall"], "F1-Score": r["f1"],
            "Train Time": f"{r['total_time_min']:.2f}min"
        })

    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))
    df_res.to_csv("outputs/eval/results_summary.csv", index=False)

    # Combined bar chart
    fig, ax = plt.subplots(figsize=(14, 6))
    colors_map = {
        "Random Forest": "#1f77b4", "Decision Tree": "#aec7e8",
        "SGD": "#ffbb78", "Gaussian Naive Bayes": "#d62728",
        "FFNN": "#2ca02c", "CNN": "#98df8a",
        "LSTM": "#ff7f0e", "Transformer": "#9467bd"
    }
    all_names = df_res["Model"].tolist()
    f1_vals   = df_res["F1-Score"].tolist()
    bars = ax.bar(all_names,
                  f1_vals,
                  color=[colors_map[n] for n in all_names],
                  alpha=0.88, edgecolor="white")
    ax.set_ylim(0, 1.12); ax.set_ylabel("F1-Score (weighted)")
    ax.set_title("All Models – F1-Score Comparison (ML + DL)", fontsize=13)
    ax.axvline(3.5, color="gray", linestyle="--", linewidth=1)
    ax.text(1.5, 1.08, "Machine Learning", ha="center", fontsize=10, color="gray")
    ax.text(5.5, 1.08, "Deep Learning",    ha="center", fontsize=10, color="gray")
    for b, v in zip(bars, f1_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/eval/final_f1_comparison.png", dpi=130)
    plt.close()

    print("\n[DONE] All results saved to outputs/")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Hybrid IDS for RPL IoT Networks – Full Pipeline")
    print("=" * 70)

    # ── Load data (swap for load_real_data() when dataset is available) ──────
    USE_REAL_DATA = os.path.isdir("data") and any(
        os.path.exists(f"data/{f}") for f in ["blackhole.csv", "dodag.csv"]
    )
    if USE_REAL_DATA:
        df = load_real_data()
    else:
        print("[INFO] Real data not found → using synthetic data for demonstration.")
        print("[INFO] Place ROUT-4-2023 CSVs in ./data/ to use real data.")
        df = generate_synthetic_data(n_per_class=80_000)

    # ── EDA ──────────────────────────────────────────────────────────────────
    # run_eda(df)

    # ── Pre-processing ────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, scaler, feat_cols = preprocess(df)

    # ── Machine Learning ──────────────────────────────────────────────────────
    ml_results = train_ml_models(X_train, X_test, y_train, y_test)

    # ── Deep Learning ─────────────────────────────────────────────────────────
    dl_results = train_dl_models(X_train, X_test, y_train, y_test)

    # ── Final report ──────────────────────────────────────────────────────────
    final_report(ml_results, dl_results)
