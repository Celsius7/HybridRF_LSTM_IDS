"""
=============================================================================
Hybrid Intrusion Detection System for RPL IoT Networks
Upgraded Pipeline – MTech / IEEE-grade Research Implementation
=============================================================================
Pipeline:
  Dataset  →  Preprocessing  →  mRMR Feature Selection
           →  Random Forest + LSTM
           →  Weighted Ensemble Voting (RF×0.7 + LSTM×0.3)
           →  Final Prediction & Evaluation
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

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Output directories ────────────────────────────────────────────────────────
for d in ["outputs/eda", "outputs/ml", "outputs/dl", "outputs/eval"]:
    os.makedirs(d, exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

N_CLASSES   = 5
N_SELECTED  = 10   # number of features to keep after mRMR

ATTACK_NAMES = {0: "Normal", 1: "Blackhole", 2: "Dodag", 3: "Flooding", 4: "Rank"}

FEATURE_COLS = [
    "time", "source", "destination", "length", "info",
    "transmission_rate_per_1000_ms", "reception_rate_per_1000_ms",
    "transmission_average_per_sec", "reception_average_per_sec",
    "transmission_count_per_sec", "reception_count_per_sec",
    "transmission_total_duration_per_sec", "reception_total_duration_per_sec",
    "dao", "dis", "dio", "label"
]


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def generate_synthetic_data(n_per_class: int = 80_000, seed: int = SEED) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors the statistical properties of
    ROUT-4-2023. Replace with load_real_data() when the real CSVs are available.
    """
    rng = np.random.default_rng(seed)
    n   = n_per_class

    # ── Normal traffic ────────────────────────────────────────────────────────
    normal = pd.DataFrame({
        "time":                                rng.uniform(0, 5000, n),
        "source":                              rng.integers(1, 20, n).astype(float),
        "destination":                         rng.integers(1, 20, n).astype(float),
        "length":                              rng.choice([0.2, 0.4, 0.6], n, p=[0.3, 0.4, 0.3]),
        "info":                                rng.uniform(0.0, 0.5, n),
        "transmission_rate_per_1000_ms":       rng.uniform(0.2, 0.6, n),
        "reception_rate_per_1000_ms":          rng.uniform(0.2, 0.6, n),
        "transmission_average_per_sec":        rng.uniform(0.1, 0.5, n),
        "reception_average_per_sec":           rng.uniform(0.1, 0.5, n),
        "transmission_count_per_sec":          rng.uniform(0.1, 0.6, n),
        "reception_count_per_sec":             rng.uniform(0.1, 0.6, n),
        "transmission_total_duration_per_sec": rng.uniform(0.0, 0.4, n),
        "reception_total_duration_per_sec":    rng.uniform(0.0, 0.4, n),
        "dao":  rng.uniform(0.0, 0.2, n),
        "dis":  rng.uniform(0.0, 0.05, n),
        "dio":  rng.uniform(0.1, 0.5, n),
        "label": 0, "category": "Normal"
    })

    # ── Blackhole attack ─────────────────────────────────────────────────────
    bh = pd.DataFrame({
        "time":                                rng.uniform(0, 5000, n),
        "source":                              rng.integers(1, 5, n).astype(float),
        "destination":                         rng.integers(1, 20, n).astype(float),
        "length":                              rng.choice([0.2, 0.8, 1.0], n, p=[0.1, 0.5, 0.4]),
        "info":                                rng.uniform(0.4, 1.0, n),
        "transmission_rate_per_1000_ms":       rng.uniform(0.6, 1.0, n),
        "reception_rate_per_1000_ms":          rng.uniform(0.0, 0.2, n),
        "transmission_average_per_sec":        rng.uniform(0.5, 1.0, n),
        "reception_average_per_sec":           rng.uniform(0.0, 0.1, n),
        "transmission_count_per_sec":          rng.uniform(0.6, 1.0, n),
        "reception_count_per_sec":             rng.uniform(0.0, 0.1, n),
        "transmission_total_duration_per_sec": rng.uniform(0.5, 1.0, n),
        "reception_total_duration_per_sec":    rng.uniform(0.0, 0.1, n),
        "dao":  rng.uniform(0.0, 0.1, n),
        "dis":  rng.uniform(0.0, 0.1, n),
        "dio":  rng.uniform(0.6, 1.0, n),
        "label": 1, "category": "Blackhole"
    })

    # ── DODAG Version Number attack ───────────────────────────────────────────
    dodag = pd.DataFrame({
        "time":                                rng.uniform(0, 5000, n),
        "source":                              rng.integers(1, 20, n).astype(float),
        "destination":                         rng.integers(1, 20, n).astype(float),
        "length":                              rng.choice([0.4, 0.6, 0.8], n, p=[0.3, 0.4, 0.3]),
        "info":                                rng.uniform(0.5, 1.0, n),
        "transmission_rate_per_1000_ms":       rng.uniform(0.5, 0.9, n),
        "reception_rate_per_1000_ms":          rng.uniform(0.4, 0.8, n),
        "transmission_average_per_sec":        rng.uniform(0.4, 0.9, n),
        "reception_average_per_sec":           rng.uniform(0.3, 0.8, n),
        "transmission_count_per_sec":          rng.uniform(0.5, 1.0, n),
        "reception_count_per_sec":             rng.uniform(0.4, 0.9, n),
        "transmission_total_duration_per_sec": rng.uniform(0.4, 0.9, n),
        "reception_total_duration_per_sec":    rng.uniform(0.3, 0.8, n),
        "dao":  rng.uniform(0.4, 1.0, n),
        "dis":  rng.uniform(0.1, 0.5, n),
        "dio":  rng.uniform(0.5, 1.0, n),
        "label": 2, "category": "Dodag"
    })

    # ── Flooding attack ───────────────────────────────────────────────────────
    flood = pd.DataFrame({
        "time":                                rng.uniform(0, 5000, n),
        "source":                              rng.integers(1, 20, n).astype(float),
        "destination":                         rng.integers(1, 20, n).astype(float),
        "length":                              rng.choice([0.2, 0.4], n, p=[0.5, 0.5]),
        "info":                                rng.uniform(0.0, 0.3, n),
        "transmission_rate_per_1000_ms":       rng.uniform(0.7, 1.0, n),
        "reception_rate_per_1000_ms":          rng.uniform(0.7, 1.0, n),
        "transmission_average_per_sec":        rng.uniform(0.7, 1.0, n),
        "reception_average_per_sec":           rng.uniform(0.7, 1.0, n),
        "transmission_count_per_sec":          rng.uniform(0.8, 1.0, n),
        "reception_count_per_sec":             rng.uniform(0.8, 1.0, n),
        "transmission_total_duration_per_sec": rng.uniform(0.7, 1.0, n),
        "reception_total_duration_per_sec":    rng.uniform(0.7, 1.0, n),
        "dao":  rng.uniform(0.0, 0.1, n),
        "dis":  rng.uniform(0.6, 1.0, n),
        "dio":  rng.uniform(0.5, 1.0, n),
        "label": 3, "category": "Flooding"
    })

    # ── Decreased Rank attack ─────────────────────────────────────────────────
    rank = pd.DataFrame({
        "time":                                rng.uniform(0, 5000, n),
        "source":                              rng.integers(1, 10, n).astype(float),
        "destination":                         rng.integers(1, 20, n).astype(float),
        "length":                              rng.choice([0.4, 0.6, 0.8, 1.0], n, p=[0.2, 0.3, 0.3, 0.2]),
        "info":                                rng.uniform(0.3, 0.8, n),
        "transmission_rate_per_1000_ms":       rng.uniform(0.4, 0.8, n),
        "reception_rate_per_1000_ms":          rng.uniform(0.3, 0.7, n),
        "transmission_average_per_sec":        rng.uniform(0.3, 0.7, n),
        "reception_average_per_sec":           rng.uniform(0.3, 0.7, n),
        "transmission_count_per_sec":          rng.uniform(0.4, 0.8, n),
        "reception_count_per_sec":             rng.uniform(0.3, 0.7, n),
        "transmission_total_duration_per_sec": rng.uniform(0.3, 0.7, n),
        "reception_total_duration_per_sec":    rng.uniform(0.3, 0.7, n),
        "dao":  rng.uniform(0.2, 0.6, n),
        "dis":  rng.uniform(0.1, 0.4, n),
        "dio":  rng.uniform(0.3, 0.8, n),
        "label": 4, "category": "Rank"
    })

    df = pd.concat([normal, bh, dodag, flood, rank], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"[DATA] Synthetic dataset  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def load_real_data(data_dir: str = "data") -> pd.DataFrame:
    """Load the ROUT-4-2023 CSVs from ./data/ when available."""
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
        tmp = pd.read_csv(path)
        tmp["label"] = lbl
        tmp["category"] = cat
        frames.append(tmp)
        print(f"  Loaded {fname}: {len(tmp):,} rows")

    normal_path = os.path.join(data_dir, "normal.csv")
    if os.path.exists(normal_path):
        tmp = pd.read_csv(normal_path)
        tmp["label"] = 0
        tmp["category"] = "Normal"
        frames.append(tmp)
        print(f"  Loaded normal.csv: {len(tmp):,} rows")

    return pd.concat(frames, ignore_index=True)


# =============================================================================
# 2. EDA (kept intact – call run_eda(df) to generate EDA plots)
# =============================================================================

def run_eda(df: pd.DataFrame) -> None:
    print("\n[EDA] Running Exploratory Data Analysis …")
    feat_cols = [c for c in FEATURE_COLS if c != "label"]

    # Class distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    order  = ["Normal", "Blackhole", "Dodag", "Flooding", "Rank"]
    counts = df["category"].value_counts().reindex(order)
    bars   = ax.bar(order, counts.values,
                    color=["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"])
    ax.set_title("Distribution of Network Records by Attack Type", fontsize=13)
    ax.set_xlabel("Category"); ax.set_ylabel("Count")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.01,
                f"{int(b.get_height()):,}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/eda/01_class_distribution.png", dpi=120)
    plt.close()

    # Correlation heatmap
    corr_cols = feat_cols + ["label"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.4, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/eda/04_correlation_heatmap.png", dpi=120)
    plt.close()

    print("[EDA] Plots saved to outputs/eda/")


# =============================================================================
# 3. PRE-PROCESSING
# =============================================================================

def preprocess(df: pd.DataFrame):
    """Scale features and split into train / test sets."""
    feat_cols = [c for c in FEATURE_COLS if c != "label"]

    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"[PREP] Train: {X_train.shape}   Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, feat_cols


# =============================================================================
# 4. mRMR FEATURE SELECTION
# =============================================================================

def _mutual_info_matrix(X: np.ndarray, y: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """
    Compute Mutual Information between every pair of features and between
    each feature and the target label using discretised bins.
    Returns (mi_feature_target, mi_feature_feature) as 1-D and 2-D arrays.
    """
    n_features = X.shape[1]

    def mi(a: np.ndarray, b: np.ndarray) -> float:
        a_bins = np.digitize(a, np.histogram_bin_edges(a, bins=n_bins))
        b_bins = np.digitize(b, np.histogram_bin_edges(b, bins=n_bins))
        joint  = np.histogram2d(a_bins, b_bins,
                                bins=[n_bins + 1, n_bins + 1])[0]
        joint /= joint.sum() + 1e-12
        pa = joint.sum(axis=1, keepdims=True)
        pb = joint.sum(axis=0, keepdims=True)
        mask = joint > 0
        val  = np.sum(joint[mask] * np.log(joint[mask] / (pa * pb + 1e-12)[mask] + 1e-12))
        return max(float(val), 0.0)

    # MI between each feature and the target
    mi_ft = np.array([mi(X[:, j], y.astype(float)) for j in range(n_features)])

    # MI between every pair of features (symmetric)
    mi_ff = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(i + 1, n_features):
            v = mi(X[:, i], X[:, j])
            mi_ff[i, j] = v
            mi_ff[j, i] = v

    return mi_ft, mi_ff


def apply_mrmr(X_train: np.ndarray, X_test: np.ndarray,
               y_train: np.ndarray, feat_cols: list,
               n_select: int = N_SELECTED) -> tuple:
    """
    mRMR (Maximum Relevance Minimum Redundancy) feature selection.

    Selects features that maximise relevance to the target label while
    minimising redundancy among already-selected features.

    Score at step k:  score(f) = MI(f, y) - (1/|S|) * Σ MI(f, s) for s in S

    Returns selected feature names, filtered X_train, filtered X_test,
    and the list of selected column indices.
    """
    print(f"\n[mRMR] Computing mutual information matrix …")
    # Use a stratified subsample for speed (keeps class balance)
    sample_size = min(20_000, X_train.shape[0])
    rng   = np.random.default_rng(SEED)
    idx   = rng.choice(X_train.shape[0], sample_size, replace=False)
    X_sub = X_train[idx]
    y_sub = y_train[idx]

    mi_ft, mi_ff = _mutual_info_matrix(X_sub, y_sub)

    n_features     = X_train.shape[1]
    selected_idx   = []
    remaining_idx  = list(range(n_features))

    # Greedy mRMR selection
    for step in range(n_select):
        if step == 0:
            # First feature: simply highest relevance
            best = int(np.argmax(mi_ft))
        else:
            scores = []
            for f in remaining_idx:
                relevance   = mi_ft[f]
                redundancy  = np.mean([mi_ff[f, s] for s in selected_idx])
                scores.append(relevance - redundancy)
            best = remaining_idx[int(np.argmax(scores))]

        selected_idx.append(best)
        remaining_idx.remove(best)

    selected_features = [feat_cols[i] for i in selected_idx]
    print(f"[mRMR] Selected {n_select} features: {selected_features}")

    X_train_sel = X_train[:, selected_idx]
    X_test_sel  = X_test[:, selected_idx]

    # Save mRMR feature importance bar chart
    relevance_scores = mi_ft[selected_idx]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, n_select))
    ax.barh(selected_features[::-1], relevance_scores[::-1], color=colors[::-1])
    ax.set_xlabel("Mutual Information (Relevance to Label)")
    ax.set_title(f"mRMR – Top {n_select} Selected Features", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/eval/mrmr_selected_features.png", dpi=130)
    plt.close()

    return selected_features, X_train_sel, X_test_sel, selected_idx


# =============================================================================
# 5. RANDOM FOREST MODEL
# =============================================================================

def train_random_forest(X_train: np.ndarray, X_test: np.ndarray,
                        y_train: np.ndarray, y_test: np.ndarray,
                        selected_features: list) -> dict:
    """Train Random Forest and collect all evaluation metrics."""
    print("\n[RF] Training Random Forest (n_estimators=200) …")
    # Use only the classes actually present in training data
    present_labels = sorted(np.unique(np.concatenate([y_train, y_test])))
    target_names   = [ATTACK_NAMES[l] for l in present_labels]

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=SEED,
        n_jobs=-1
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred      = clf.predict(X_test)
    y_prob      = clf.predict_proba(X_test)   # shape (N, n_classes)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Per-class FPR and FNR from confusion matrix
    cm       = confusion_matrix(y_test, y_pred, labels=present_labels)
    fpr, fnr = _fpr_fnr(cm)

    # ROC-AUC (one-vs-rest, macro)
    try:
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro",
                            labels=present_labels)
    except Exception:
        auc = float("nan")

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  FPR (macro avg): {fpr:.4f}   FNR (macro avg): {fnr:.4f}")
    print(f"  Training Time  : {train_time:.2f}s")
    print("\n" + classification_report(y_test, y_pred, labels=present_labels,
                                       target_names=target_names, zero_division=0))

    # Confusion matrix plot
    _save_confusion_matrix(cm, target_names, "Random Forest", "outputs/ml/cm_rf.png")

    # Feature importance plot
    importances = clf.feature_importances_
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = plt.cm.plasma(np.linspace(0.2, 0.9, len(selected_features)))
    order   = np.argsort(importances)
    ax.barh(
        [selected_features[i] for i in order],
        importances[order],
        color=colors
    )
    ax.set_xlabel("Gini Importance")
    ax.set_title("Random Forest – Feature Importances (mRMR features)", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/ml/rf_feature_importance.png", dpi=130)
    plt.close()

    return {
        "model": clf, "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "auc": auc, "fpr": fpr, "fnr": fnr, "train_time": train_time
    }


# =============================================================================
# 6. LSTM MODEL
# =============================================================================
def build_lstm_model(n_features: int, n_classes: int) -> keras.Model:
    """
    LSTM architecture:
      LSTM(128) → Dropout(0.3) → Dense(64, relu) → Dropout(0.3) → Dense(n_classes, softmax)
    """
    inp = keras.Input(shape=(n_features, 1), name="lstm_input")
    x   = layers.LSTM(128, return_sequences=False, name="lstm_layer")(inp)
    x   = layers.Dropout(0.3, name="dropout_1")(x)
    x   = layers.Dense(64, activation="relu", name="dense_1")(x)
    x   = layers.Dropout(0.3, name="dropout_2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="output")(x)
    return keras.Model(inp, out, name="LSTM")


def train_lstm(X_train: np.ndarray, X_test: np.ndarray,
               y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """Train LSTM model and collect all evaluation metrics."""
    print("\n[LSTM] Training LSTM model …")

    # ── KEY FIX: remap labels to 0-based contiguous integers ──────────────
    present_labels = sorted(np.unique(np.concatenate([y_train, y_test])))
    label_to_idx   = {lbl: idx for idx, lbl in enumerate(present_labels)}
    y_train_mapped = np.array([label_to_idx[l] for l in y_train])
    y_test_mapped  = np.array([label_to_idx[l] for l in y_test])
    # ───────────────────────────────────────────────────────────────────────

    target_names     = [ATTACK_NAMES[l] for l in present_labels]
    n_features       = X_train.shape[1]
    n_classes_actual = len(present_labels)

    print(f"  Labels found  : {present_labels}")
    print(f"  Mapped to     : {list(range(n_classes_actual))}")
    print(f"  n_classes     : {n_classes_actual}")

    # Reshape to (samples, time_steps=n_features, channels=1)
    X_tr_3d = X_train[..., np.newaxis]
    X_te_3d = X_test[..., np.newaxis]

    model = build_lstm_model(n_features, n_classes=n_classes_actual)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    t0 = time.time()
    history = model.fit(
        X_tr_3d, y_train_mapped,          # use mapped labels
        epochs=25,
        batch_size=256,
        validation_split=0.10,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, verbose=1
            )
        ]
    )
    train_time = (time.time() - t0) / 60  # minutes

    y_prob       = model.predict(X_te_3d, verbose=0)   # shape (N, n_classes)
    y_pred_mapped = np.argmax(y_prob, axis=1)

    # ── Remap predictions back to original label space for metrics ─────────
    idx_to_label = {idx: lbl for lbl, idx in label_to_idx.items()}
    y_pred       = np.array([idx_to_label[i] for i in y_pred_mapped])
    # ───────────────────────────────────────────────────────────────────────

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm       = confusion_matrix(y_test, y_pred, labels=present_labels)
    fpr, fnr = _fpr_fnr(cm)

    try:
        auc = roc_auc_score(
            y_test_mapped, y_prob,
            multi_class="ovr", average="macro"
        )
    except Exception:
        auc = float("nan")

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  FPR (macro avg): {fpr:.4f}   FNR (macro avg): {fnr:.4f}")
    print(f"  Training Time  : {train_time:.2f} min")
    print("\n" + classification_report(
        y_test, y_pred,
        labels=present_labels,
        target_names=target_names,
        zero_division=0
    ))

    # Training curves
    _plot_training_history(history, "LSTM", len(history.history["accuracy"]))

    # Confusion matrix
    _save_confusion_matrix(cm, target_names, "LSTM", "outputs/dl/cm_lstm.png")

    return {
        "model"         : model,
        "y_pred"        : y_pred,
        "y_prob"        : y_prob,
        "accuracy"      : acc,
        "precision"     : prec,
        "recall"        : rec,
        "f1"            : f1,
        "auc"           : auc,
        "fpr"           : fpr,
        "fnr"           : fnr,
        "train_time_min": train_time,
        "label_to_idx"  : label_to_idx,   # save mapping for hybrid ensemble
    }


# =============================================================================
# 7. WEIGHTED ENSEMBLE VOTING
# =============================================================================

RF_WEIGHT   = 0.7
LSTM_WEIGHT = 0.3


def weighted_ensemble(rf_prob: np.ndarray, lstm_prob: np.ndarray,
                      y_test: np.ndarray) -> dict:
    """
    Combine RF and LSTM probability outputs with fixed weights:
        final_prob = 0.7 × rf_prob + 0.3 × lstm_prob
        final_pred = argmax(final_prob)
    """
    print("\n[ENSEMBLE] Computing weighted hybrid predictions …")
    final_prob = RF_WEIGHT * rf_prob + LSTM_WEIGHT * lstm_prob
    y_pred     = np.argmax(final_prob, axis=1)
    present_labels = sorted(np.unique(y_test))
    target_names   = [ATTACK_NAMES[l] for l in present_labels]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm       = confusion_matrix(y_test, y_pred, labels=present_labels)
    fpr, fnr = _fpr_fnr(cm)

    try:
        auc = roc_auc_score(y_test, final_prob, multi_class="ovr", average="macro",
                            labels=present_labels)
    except Exception:
        auc = float("nan")

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  FPR (macro avg): {fpr:.4f}   FNR (macro avg): {fnr:.4f}")
    print("\n" + classification_report(y_test, y_pred, labels=present_labels,
                                       target_names=target_names, zero_division=0))

    # Confusion matrix
    _save_confusion_matrix(cm, target_names, "Hybrid Ensemble",
                           "outputs/eval/cm_hybrid_ensemble.png")

    return {
        "y_pred": y_pred, "y_prob": final_prob,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "auc": auc, "fpr": fpr, "fnr": fnr
    }


# =============================================================================
# 8. FINAL EVALUATION & REPORTING
# =============================================================================

def final_report(rf_res: dict, lstm_res: dict, ens_res: dict) -> None:
    """Build comparison table, save CSV, and generate final bar plots."""
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)

    rows = [
        {
            "Model":     "Random Forest",
            "Accuracy":  rf_res["accuracy"],
            "Precision": rf_res["precision"],
            "Recall":    rf_res["recall"],
            "F1-Score":  rf_res["f1"],
            "ROC-AUC":   rf_res["auc"],
            "FPR":       rf_res["fpr"],
            "FNR":       rf_res["fnr"],
            "Train Time": f"{rf_res['train_time']:.2f}s",
        },
        {
            "Model":     "LSTM",
            "Accuracy":  lstm_res["accuracy"],
            "Precision": lstm_res["precision"],
            "Recall":    lstm_res["recall"],
            "F1-Score":  lstm_res["f1"],
            "ROC-AUC":   lstm_res["auc"],
            "FPR":       lstm_res["fpr"],
            "FNR":       lstm_res["fnr"],
            "Train Time": f"{lstm_res['train_time_min']:.2f}min",
        },
        {
            "Model":     "Hybrid Ensemble",
            "Accuracy":  ens_res["accuracy"],
            "Precision": ens_res["precision"],
            "Recall":    ens_res["recall"],
            "F1-Score":  ens_res["f1"],
            "ROC-AUC":   ens_res["auc"],
            "FPR":       ens_res["fpr"],
            "FNR":       ens_res["fnr"],
            "Train Time": "N/A",
        },
    ]

    df_res = pd.DataFrame(rows)
    # Round numeric columns
    numeric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "FPR", "FNR"]
    df_res[numeric_cols] = df_res[numeric_cols].round(4)

    print(df_res.to_string(index=False))
    df_res.to_csv("outputs/eval/results_summary.csv", index=False)
    print("\n[SAVED] outputs/eval/results_summary.csv")

    # ── Grouped bar chart: Accuracy / Precision / Recall / F1 ────────────────
    model_names = df_res["Model"].tolist()
    metrics     = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors      = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    x = np.arange(len(model_names)); w = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = df_res[m].tolist()
        bars = ax.bar(x + i * w, vals, w, label=m, color=c, alpha=0.87)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + 1.5 * w)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Hybrid IDS – Model Comparison (RF vs LSTM vs Ensemble)", fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/eval/final_comparison.png", dpi=130)
    plt.close()
    print("[SAVED] outputs/eval/final_comparison.png")

    # ── ROC-AUC & FPR/FNR bar chart ───────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    auc_vals = df_res["ROC-AUC"].tolist()
    b = ax.bar(model_names, auc_vals,
               color=["#1f77b4", "#ff7f0e", "#9467bd"], alpha=0.87)
    ax.set_ylim(0, 1.12); ax.set_ylabel("ROC-AUC (macro OVR)")
    ax.set_title("ROC-AUC Comparison", fontsize=12)
    for bar, v in zip(b, auc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)

    ax = axes[1]
    x2 = np.arange(len(model_names)); w2 = 0.30
    ax.bar(x2 - w2 / 2, df_res["FPR"].tolist(), w2,
           label="FPR", color="#e377c2", alpha=0.87)
    ax.bar(x2 + w2 / 2, df_res["FNR"].tolist(), w2,
           label="FNR", color="#8c564b", alpha=0.87)
    ax.set_xticks(x2); ax.set_xticklabels(model_names)
    ax.set_ylim(0, 0.5); ax.set_ylabel("Rate")
    ax.set_title("False Positive Rate vs False Negative Rate", fontsize=12)
    ax.legend()

    plt.tight_layout()
    plt.savefig("outputs/eval/auc_fpr_fnr.png", dpi=130)
    plt.close()
    print("[SAVED] outputs/eval/auc_fpr_fnr.png")

    print("\n[DONE] All results saved under outputs/")


# =============================================================================
# HELPER UTILITIES
# =============================================================================

def _fpr_fnr(cm: np.ndarray) -> tuple:
    """
    Compute macro-averaged False Positive Rate and False Negative Rate
    from a multi-class confusion matrix.

    FPR_k = FP_k / (FP_k + TN_k)
    FNR_k = FN_k / (FN_k + TP_k)
    """
    n = cm.shape[0]
    fpr_list, fnr_list = [], []
    for k in range(n):
        tp = cm[k, k]
        fn = cm[k, :].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp

        fpr_list.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        fnr_list.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)

    return float(np.mean(fpr_list)), float(np.mean(fnr_list))


def _save_confusion_matrix(cm: np.ndarray, target_names: list,
                            title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_title(f"Confusion Matrix – {title}", fontsize=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def _plot_training_history(history, name: str, epochs: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title(f"{name} – Accuracy"); ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy"); ax1.legend()

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title(f"{name} – Loss"); ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss"); ax2.legend()

    plt.suptitle(f"Training History – {name}", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"outputs/dl/history_{name}.png", dpi=120)
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Hybrid IDS for RPL IoT Networks  –  Upgraded Pipeline")
    print("RF + LSTM + mRMR Feature Selection + Weighted Ensemble Voting")
    print("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    USE_REAL_DATA = os.path.isdir("data") and any(
        os.path.exists(f"data/{f}") for f in ["blackhole.csv", "dodag.csv"]
    )
    if USE_REAL_DATA:
        print("[DATA] Loading real dataset from ./data/ …")
        df = load_real_data()
    else:
        print("[INFO] Real data not found → using synthetic data.")
        print("[INFO] Place ROUT-4-2023 CSVs in ./data/ to use real data.\n")
        df = generate_synthetic_data(n_per_class=80_000)

    # ── 2. EDA (optional – uncomment to generate EDA plots) ──────────────────
    # run_eda(df)

    # ── 3. Pre-processing ─────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, scaler, feat_cols = preprocess(df)

    # ── 4. mRMR Feature Selection ─────────────────────────────────────────────
    selected_features, X_train_sel, X_test_sel, sel_idx = apply_mrmr(
        X_train, X_test, y_train, feat_cols, n_select=N_SELECTED
    )

    # ── 5. Train Random Forest (on selected features) ─────────────────────────
    rf_results = train_random_forest(
        X_train_sel, X_test_sel, y_train, y_test, selected_features
    )

    # ── 6. Train LSTM (on selected features) ──────────────────────────────────
    lstm_results = train_lstm(X_train_sel, X_test_sel, y_train, y_test)

    # ── 7. Weighted Ensemble ──────────────────────────────────────────────────
    ens_results = weighted_ensemble(
        rf_results["y_prob"],
        lstm_results["y_prob"],
        y_test
    )

    # ── 8. Final report ───────────────────────────────────────────────────────
    final_report(rf_results, lstm_results, ens_results)