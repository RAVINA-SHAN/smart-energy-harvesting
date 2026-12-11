"""
ml_model.py
-----------
Random Forest crowd-density classification, training/evaluation pipeline,
sensor-derived feature extraction, and peak footfall period detection
for the Smart Flooring System.

Classes:
    LOW      : Sparse / quiet corridor traffic (< ~12 steps/min)
    MODERATE : Steady normal footfall (~12 to 32 steps/min)
    HIGH     : Dense crowd / surge (> ~32 steps/min or high single-section burst)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from data_processor import aggregate_by_interval


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "random_forest.pkl"

CROWD_CLASSES = ["LOW", "MODERATE", "HIGH"]

FEATURE_COLUMNS = [
    "footfall_rate_per_min",
    "section_a_rate",
    "section_b_rate",
    "section_imbalance",
    "mean_voltage",
    "peak_voltage",
    "voltage_std",
    "active_ratio",
]

CROWD_COLORS = {
    "LOW": "#26745A",       # Emerald Green
    "MODERATE": "#D99A35",  # Muted Amber
    "HIGH": "#C64B45",      # Muted Red
}


@dataclass(frozen=True)
class CrowdPrediction:
    """Result of running the trained Random Forest on a live sensor window."""

    label: str
    confidence: float
    probabilities: Dict[str, float]
    features: Dict[str, float]
    window_seconds: int
    sample_count: int


def generate_labelled_training_data(
    samples_per_class: int = 600,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a properly labelled, domain-grounded training dataset representing
    1-minute smart-flooring sensor intervals across LOW, MODERATE, and HIGH
    crowd density regimes (including asymmetric Section A/B surges).
    """
    rng = np.random.default_rng(random_state)
    records: List[Dict[str, Any]] = []

    # 1. LOW density: 0 - 11 steps/min, sparse IR triggers, low mean piezo voltage
    for _ in range(samples_per_class):
        total_rate = float(rng.uniform(0.0, 11.5))
        split = float(rng.uniform(0.25, 0.75))
        sec_a_rate = total_rate * split
        sec_b_rate = total_rate * (1.0 - split)
        imbalance = abs(sec_a_rate - sec_b_rate) / max(1.0, total_rate)
        active_ratio = float(np.clip((total_rate / 30.0) + rng.normal(0.03, 0.04), 0.0, 0.40))
        mean_v = float(np.clip(0.12 + 0.08 * total_rate + rng.normal(0.0, 0.18), 0.02, 2.2))
        peak_v = float(np.clip(mean_v + rng.uniform(0.4, 2.4) if total_rate > 0.5 else rng.uniform(0.05, 0.4), mean_v, 4.5))
        v_std = float(np.clip((peak_v - mean_v) * rng.uniform(0.25, 0.48), 0.01, 1.4))

        records.append(
            {
                "footfall_rate_per_min": round(total_rate, 3),
                "section_a_rate": round(sec_a_rate, 3),
                "section_b_rate": round(sec_b_rate, 3),
                "section_imbalance": round(imbalance, 4),
                "mean_voltage": round(mean_v, 4),
                "peak_voltage": round(peak_v, 4),
                "voltage_std": round(v_std, 4),
                "active_ratio": round(active_ratio, 4),
                "label": "LOW",
            }
        )

    # 2. MODERATE density: 11 - 33 steps/min, steady pedestrian traffic
    for _ in range(samples_per_class):
        total_rate = float(rng.uniform(11.0, 33.0))
        split = float(rng.uniform(0.20, 0.80))
        sec_a_rate = total_rate * split
        sec_b_rate = total_rate * (1.0 - split)
        imbalance = abs(sec_a_rate - sec_b_rate) / max(1.0, total_rate)
        active_ratio = float(np.clip(0.28 + (total_rate - 11.0) / 55.0 + rng.normal(0.0, 0.06), 0.20, 0.78))
        mean_v = float(np.clip(1.05 + 0.065 * total_rate + rng.normal(0.0, 0.28), 0.8, 4.2))
        peak_v = float(np.clip(mean_v + rng.uniform(0.8, 2.6), mean_v, 6.2))
        v_std = float(np.clip((peak_v - mean_v) * rng.uniform(0.30, 0.55), 0.2, 2.1))

        records.append(
            {
                "footfall_rate_per_min": round(total_rate, 3),
                "section_a_rate": round(sec_a_rate, 3),
                "section_b_rate": round(sec_b_rate, 3),
                "section_imbalance": round(imbalance, 4),
                "mean_voltage": round(mean_v, 4),
                "peak_voltage": round(peak_v, 4),
                "voltage_std": round(v_std, 4),
                "active_ratio": round(active_ratio, 4),
                "label": "MODERATE",
            }
        )

    # 3. HIGH density: 32 - 85 steps/min (balanced crowd or concentrated directional surge)
    for idx in range(samples_per_class):
        total_rate = float(rng.uniform(31.5, 85.0))
        # Include 30% asymmetric surge examples (e.g., crowding in Section A or B)
        if idx % 3 == 0:
            split = float(rng.choice([rng.uniform(0.75, 0.92), rng.uniform(0.08, 0.25)]))
        else:
            split = float(rng.uniform(0.32, 0.68))
        sec_a_rate = total_rate * split
        sec_b_rate = total_rate * (1.0 - split)
        imbalance = abs(sec_a_rate - sec_b_rate) / max(1.0, total_rate)
        active_ratio = float(np.clip(0.62 + (total_rate - 31.5) / 110.0 + rng.normal(0.0, 0.05), 0.55, 1.0))
        mean_v = float(np.clip(2.4 + 0.045 * total_rate + rng.normal(0.0, 0.35), 1.9, 6.5))
        peak_v = float(np.clip(mean_v + rng.uniform(0.9, 2.5), mean_v, 7.8))
        v_std = float(np.clip((peak_v - mean_v) * rng.uniform(0.28, 0.52), 0.25, 2.3))

        records.append(
            {
                "footfall_rate_per_min": round(total_rate, 3),
                "section_a_rate": round(sec_a_rate, 3),
                "section_b_rate": round(sec_b_rate, 3),
                "section_imbalance": round(imbalance, 4),
                "mean_voltage": round(mean_v, 4),
                "peak_voltage": round(peak_v, 4),
                "voltage_std": round(v_std, 4),
                "active_ratio": round(active_ratio, 4),
                "label": "HIGH",
            }
        )

    return pd.DataFrame(records)


def train_and_save_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    samples_per_class: int = 600,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train a RandomForestClassifier on labelled smart-flooring interval data,
    evaluate on a stratified 20% hold-out test set, and save to disk.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_labelled_training_data(
        samples_per_class=samples_per_class,
        random_state=random_state,
    )

    X = dataset[FEATURE_COLUMNS]
    y = dataset["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=CROWD_CLASSES).tolist()
    report = classification_report(
        y_test, y_pred, labels=CROWD_CLASSES, output_dict=True, zero_division=0
    )
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)
    }

    bundle: Dict[str, Any] = {
        "model": clf,
        "feature_columns": FEATURE_COLUMNS,
        "classes": CROWD_CLASSES,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importances": importances,
    }

    joblib.dump(bundle, model_path)
    return bundle


def load_or_train_model(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load the persisted Random Forest bundle, or train one if absent/invalid."""
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if (
                isinstance(bundle, dict)
                and "model" in bundle
                and bundle.get("feature_columns") == FEATURE_COLUMNS
            ):
                return bundle
        except Exception:
            pass
    return train_and_save_model(model_path=model_path)


def extract_window_features(
    df: pd.DataFrame,
    window_seconds: int = 60,
) -> Tuple[Dict[str, float], int]:
    """
    Compute the 8 Random Forest features directly from actual sensor readings
    within the latest `window_seconds` interval.
    Returns (features_dict, sample_count).
    """
    if df.empty:
        return {feat: 0.0 for feat in FEATURE_COLUMNS}, 0

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    latest_ts = work["timestamp"].max()
    earliest_ts = work["timestamp"].min()
    cutoff = latest_ts - pd.Timedelta(seconds=window_seconds)
    window_df = work[work["timestamp"] >= cutoff]

    if window_df.empty:
        return {feat: 0.0 for feat in FEATURE_COLUMNS}, 0

    # Normalize step count to steps/minute using the effective observed span
    # (capped at window_seconds, with a 10s floor when data just started arriving).
    observed_span = (latest_ts - earliest_ts).total_seconds()
    effective_seconds = min(float(window_seconds), max(10.0, observed_span))
    scale_to_min = 60.0 / effective_seconds

    sec_a_sum = float(window_df["section_a"].sum())
    sec_b_sum = float(window_df["section_b"].sum())
    total_sum = sec_a_sum + sec_b_sum

    sec_a_rate = sec_a_sum * scale_to_min
    sec_b_rate = sec_b_sum * scale_to_min
    total_rate = total_sum * scale_to_min
    imbalance = abs(sec_a_sum - sec_b_sum) / max(1.0, total_sum)

    voltages = pd.to_numeric(window_df["voltage"], errors="coerce").fillna(0.0)
    mean_v = float(voltages.mean())
    peak_v = float(voltages.max())
    v_std = float(voltages.std(ddof=0)) if len(voltages) > 1 else 0.0
    active_ratio = float(((window_df["section_a"] + window_df["section_b"]) > 0).mean())

    features = {
        "footfall_rate_per_min": round(total_rate, 3),
        "section_a_rate": round(sec_a_rate, 3),
        "section_b_rate": round(sec_b_rate, 3),
        "section_imbalance": round(imbalance, 4),
        "mean_voltage": round(mean_v, 4),
        "peak_voltage": round(peak_v, 4),
        "voltage_std": round(v_std, 4),
        "active_ratio": round(active_ratio, 4),
    }
    return features, int(len(window_df))


def predict_crowd_density(
    df: pd.DataFrame,
    model_bundle: Dict[str, Any],
    window_seconds: int = 60,
) -> CrowdPrediction:
    """
    Predict current crowd density (LOW / MODERATE / HIGH) using the trained
    Random Forest model and real sensor-derived features.
    """
    features, sample_count = extract_window_features(df, window_seconds=window_seconds)
    clf: RandomForestClassifier = model_bundle["model"]
    feature_df = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

    probs_arr = clf.predict_proba(feature_df)[0]
    class_labels = list(clf.classes_)
    prob_map = {cls: round(float(prob), 4) for cls, prob in zip(class_labels, probs_arr)}
    for cls in CROWD_CLASSES:
        prob_map.setdefault(cls, 0.0)

    predicted_label = str(clf.predict(feature_df)[0])
    confidence = float(prob_map.get(predicted_label, 0.0))

    return CrowdPrediction(
        label=predicted_label,
        confidence=confidence,
        probabilities=prob_map,
        features=features,
        window_seconds=window_seconds,
        sample_count=sample_count,
    )


def analyze_intervals_and_peaks(
    df: pd.DataFrame,
    model_bundle: Dict[str, Any],
    freq: str = "1min",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate historical sensor data into time intervals, classify each interval
    with the Random Forest model, and return (all_intervals_df, peak_periods_df).
    """
    intervals = aggregate_by_interval(df, freq=freq)
    if intervals.empty:
        return intervals, intervals

    # Convert interval counts to per-minute rates matching model training scale
    freq_seconds = max(1.0, pd.to_timedelta(freq).total_seconds())
    scale_to_min = 60.0 / freq_seconds

    feat_rows = pd.DataFrame(
        {
            "footfall_rate_per_min": intervals["total_steps"] * scale_to_min,
            "section_a_rate": intervals["section_a"] * scale_to_min,
            "section_b_rate": intervals["section_b"] * scale_to_min,
            "section_imbalance": (
                (intervals["section_a"] - intervals["section_b"]).abs()
                / intervals["total_steps"].clip(lower=1)
            ),
            "mean_voltage": intervals["mean_voltage"],
            "peak_voltage": intervals["peak_voltage"],
            "voltage_std": intervals["voltage_std"],
            "active_ratio": intervals["active_ratio"],
        }
    )

    clf: RandomForestClassifier = model_bundle["model"]
    preds = clf.predict(feat_rows[FEATURE_COLUMNS])
    probs = clf.predict_proba(feat_rows[FEATURE_COLUMNS])
    max_probs = probs.max(axis=1)

    intervals["footfall_rate_per_min"] = feat_rows["footfall_rate_per_min"].round(1)
    intervals["predicted_density"] = preds
    intervals["confidence_pct"] = (max_probs * 100.0).round(1)
    intervals["dominant_section"] = np.where(
        intervals["section_a"] > intervals["section_b"],
        "Section A",
        np.where(intervals["section_b"] > intervals["section_a"], "Section B", "Balanced"),
    )

    # Identify peak footfall periods: intervals classified HIGH or in the top 25% of steps
    q75 = float(intervals["total_steps"].quantile(0.75))
    peak_mask = (intervals["predicted_density"] == "HIGH") | (
        (intervals["total_steps"] >= q75) & (intervals["total_steps"] > 0)
    )
    peaks = (
        intervals[peak_mask]
        .sort_values(["total_steps", "timestamp"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return intervals, peaks


if __name__ == "__main__":
    print("Training Random Forest crowd density classifier...")
    result = train_and_save_model()
    print(f"Saved model to: {DEFAULT_MODEL_PATH}")
    print(f"Trained at:     {result['trained_at']}")
    print(f"Train samples:  {result['training_samples']} | Test samples: {result['test_samples']}")
    print(f"Test Accuracy:  {result['accuracy'] * 100:.2f}%")
    print(f"Macro F1 Score: {result['macro_f1']:.4f}")
    print("Feature Importances:")
    for name, score in sorted(result["feature_importances"].items(), key=lambda x: -x[1]):
        print(f"  - {name:24s}: {score:.4f}")
