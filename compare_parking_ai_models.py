"""
Compare the existing Birmingham model and synthetic four-bay model
on the SAME chronological test set built from synthetic_parking_4bay.csv.

This script does NOT modify either model, parking_system.py, or parking.db.
The test data is simulated, so results are NOT real-world validation.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "synthetic_parking_4bay.csv"
MODEL_FILES = {
    "Original Birmingham": BASE_DIR / "parking_model.pkl",
    "Synthetic four-bay": BASE_DIR / "parking_model_synthetic.pkl",
}
HORIZON_MINUTES = 30
FULL_THRESHOLD = 0.80
FEATURE_NAMES = [
    "occ_rate_now",
    "occ_change_30m",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
]


def build_test_pairs():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DATA_FILE}. Run generate_synthetic_train_ai.py first."
        )

    df = pd.read_csv(DATA_FILE)
    required = {"SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Synthetic CSV is missing columns: {sorted(missing)}")

    df["ts"] = pd.to_datetime(df["LastUpdated"], errors="coerce")
    df = df.dropna(subset=["ts", "SystemCodeNumber", "Capacity", "Occupancy"]).copy()
    df = df[df["Capacity"] > 0].copy()
    df["occ_rate"] = np.clip(df["Occupancy"] / df["Capacity"], 0.0, 1.0)
    df = df.sort_values(["SystemCodeNumber", "ts"]).reset_index(drop=True)

    records = []
    for site, group in df.groupby("SystemCodeNumber", sort=False):
        group = group.reset_index(drop=True)
        for i in range(1, len(group) - 1):
            dt_prev = (group["ts"].iloc[i] - group["ts"].iloc[i - 1]).total_seconds() / 60.0
            dt_next = (group["ts"].iloc[i + 1] - group["ts"].iloc[i]).total_seconds() / 60.0
            if not (20.0 <= dt_prev <= 45.0 and 25.0 <= dt_next <= 35.0):
                continue

            current = float(group["occ_rate"].iloc[i])
            previous = float(group["occ_rate"].iloc[i - 1])
            future = float(group["occ_rate"].iloc[i + 1])
            ts = group["ts"].iloc[i]
            weekday = int(ts.weekday())

            records.append({
                "site": site,
                "date": ts.date(),
                "current_ts": ts,
                "target_ts": group["ts"].iloc[i + 1],
                "occ_rate_now": current,
                "occ_change_30m": (current - previous) * (30.0 / dt_prev),
                "hour_of_day": ts.hour + ts.minute / 60.0,
                "day_of_week": weekday,
                "is_weekend": int(weekday >= 5),
                "target_occ_next": future,
            })

    pairs = pd.DataFrame(records)
    if pairs.empty:
        raise ValueError("No eligible 30-minute pairs were built.")

    # Match the chronological split used by the synthetic training script.
    unique_dates = sorted(pairs["date"].unique())
    if len(unique_dates) < 2:
        raise ValueError("Not enough dates for chronological test split.")
    cutoff_date = unique_dates[int(len(unique_dates) * 0.80)]
    test_start = pd.Timestamp(cutoff_date)
    test = pairs[pairs["current_ts"] >= test_start].copy()

    if test.empty:
        raise ValueError("The common test set is empty.")

    y_class = (test["target_occ_next"].to_numpy() >= FULL_THRESHOLD).astype(int)
    if len(np.unique(y_class)) != 2:
        raise ValueError(
            "The common test set must contain both full and not-full examples."
        )

    return test, cutoff_date


def prepare_features(test, bundle):
    features = list(bundle.get("features", []))
    if features != FEATURE_NAMES:
        raise ValueError(
            f"Model feature mismatch. Expected {FEATURE_NAMES}, got {features}"
        )

    x = test[FEATURE_NAMES].to_numpy(dtype=float).copy()

    # Apply each model's own training bounds, matching the usual runtime
    # practice of keeping incoming features within the model's learned range.
    bounds = bundle.get("change_bounds")
    if bounds and len(bounds) == 2:
        change_index = FEATURE_NAMES.index("occ_change_30m")
        x[:, change_index] = np.clip(x[:, change_index], bounds[0], bounds[1])

    hour_bounds = bundle.get("hour_bounds")
    if hour_bounds and len(hour_bounds) == 2:
        hour_index = FEATURE_NAMES.index("hour_of_day")
        x[:, hour_index] = np.clip(x[:, hour_index], hour_bounds[0], hour_bounds[1])

    return x


def evaluate_model(label, model_path, test):
    if not model_path.exists():
        print(f"\n[{label}] NOT FOUND: {model_path.name}")
        return None

    bundle = joblib.load(model_path)
    if bundle.get("schema_version") != 2:
        raise ValueError(f"{model_path.name} is not schema_version 2.")
    if int(bundle.get("horizon_minutes", -1)) != HORIZON_MINUTES:
        raise ValueError(f"{model_path.name} does not use a 30-minute horizon.")
    if not np.isclose(float(bundle.get("full_threshold", -1)), FULL_THRESHOLD):
        raise ValueError(f"{model_path.name} does not use the 80% full threshold.")

    x = prepare_features(test, bundle)
    y_current = test["occ_rate_now"].to_numpy(dtype=float)
    y_future = test["target_occ_next"].to_numpy(dtype=float)
    y_true_class = (y_future >= FULL_THRESHOLD).astype(int)

    predicted_delta = bundle["regressor"].predict(x)
    predicted_occupancy = np.clip(y_current + predicted_delta, 0.0, 1.0)

    probabilities = bundle["classifier"].predict_proba(x)[:, 1]
    predicted_class = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_class, predicted_class, labels=[0, 1]
    ).ravel()

    metrics = {
        "MAE (%)": mean_absolute_error(y_future, predicted_occupancy) * 100,
        "RMSE (%)": np.sqrt(mean_squared_error(y_future, predicted_occupancy)) * 100,
        "R2": None,
        "Accuracy (%)": accuracy_score(y_true_class, predicted_class) * 100,
        "Balanced accuracy (%)": balanced_accuracy_score(y_true_class, predicted_class) * 100,
        "Precision (%)": precision_score(y_true_class, predicted_class, zero_division=0) * 100,
        "Recall (%)": recall_score(y_true_class, predicted_class, zero_division=0) * 100,
        "F1": f1_score(y_true_class, predicted_class, zero_division=0),
        "AUC": roc_auc_score(y_true_class, probabilities),
        "Brier": brier_score_loss(y_true_class, probabilities),
        "False-positive rate (%)": (fp / (fp + tn) * 100) if (fp + tn) else 0.0,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }

    # R2 is included for consistency with the training scripts.
    from sklearn.metrics import r2_score
    metrics["R2"] = r2_score(y_future, predicted_occupancy)

    print(f"\n=== {label} ===")
    print(f"Model file: {model_path.name}")
    print(f"Training data type: {bundle.get('training_data_type', 'Not recorded')}")
    print(f"Hour bounds: {bundle.get('hour_bounds')} | Change bounds: {bundle.get('change_bounds')}")
    for key, value in metrics.items():
        if isinstance(value, (int, np.integer)):
            print(f"{key:24s}: {value}")
        else:
            print(f"{key:24s}: {value:.4f}")

    return metrics


def main():
    print("=== Common-Test Comparison: 30-Minute Four-Bay Parking AI ===")
    print("WARNING: The common test set is synthetic, not real parking data.")

    test, cutoff_date = build_test_pairs()
    print(f"Test dataset: {DATA_FILE.name}")
    print(f"Chronological test start: {cutoff_date}")
    print(f"Common test samples: {len(test):,}")
    print(f"Actual full cases (>=80%): "
          f"{int((test['target_occ_next'].to_numpy() >= FULL_THRESHOLD).sum()):,}")
    print("Both models are evaluated on exactly the same rows.")

    results = {}
    for label, path in MODEL_FILES.items():
        try:
            results[label] = evaluate_model(label, path, test)
        except Exception as exc:
            print(f"\n[{label}] ERROR: {exc}")
            results[label] = None

    print("\n=== Interpretation guide ===")
    print("- Lower MAE and RMSE are better for occupancy forecasting.")
    print("- Higher precision means fewer false full-occupancy warnings.")
    print("- Higher recall means fewer missed full-occupancy cases.")
    print("- Higher F1 balances precision and recall.")
    print("- Lower Brier score is better for probability quality.")
    print("- Compare all metrics together; do not choose by accuracy alone.")
    print("\nNo model files, application code, or database were modified.")
    print("These results describe synthetic test data only.")


if __name__ == "__main__":
    main()
