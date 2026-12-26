"""Generate a clearly labelled synthetic four-bay parking dataset and train a
30-minute Random Forest model compatible with the project's Stage-2 runtime.

IMPORTANT:
- The generated records are simulated, NOT real parking measurements.
- Metrics from this synthetic dataset must NOT be reported as real-world accuracy.
- The script writes a separate model file and does NOT overwrite parking_model.pkl.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "synthetic_parking_4bay.csv"
MODEL_FILE = BASE_DIR / "parking_model_synthetic.pkl"

RANDOM_SEED = 20261223
N_SYNTHETIC_SITES = 10
N_DAYS = 120
START_DATE = pd.Timestamp("2026-01-01")
SAMPLE_MINUTES = 30
HORIZON_MINUTES = 30
FULL_THRESHOLD = 0.80
FEATURE_NAMES = [
    "occ_rate_now",
    "occ_change_30m",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
]


def arrival_probability(hour: float, is_weekend: bool, demand_factor: float, day_factor: float) -> float:
    """Probability that each available bay receives an arrival in one 30-min step."""
    if is_weekend:
        if 8 <= hour < 11:
            base = 0.08
        elif 11 <= hour < 17:
            base = 0.18
        elif 17 <= hour < 21:
            base = 0.13
        else:
            base = 0.025
    else:
        if 6 <= hour < 8:
            base = 0.10
        elif 8 <= hour < 10:
            base = 0.23
        elif 10 <= hour < 15:
            base = 0.11
        elif 15 <= hour < 18:
            base = 0.10
        elif 18 <= hour < 21:
            base = 0.14
        else:
            base = 0.02
    return float(np.clip(base * demand_factor * day_factor, 0.0, 0.60))


def departure_probability(hour: float, stay_factor: float) -> float:
    """Probability that each occupied bay becomes free in one 30-min step."""
    if 0 <= hour < 6:
        base = 0.19
    elif 6 <= hour < 9:
        base = 0.10
    elif 9 <= hour < 15:
        base = 0.07
    elif 15 <= hour < 19:
        base = 0.13
    elif 19 <= hour < 22:
        base = 0.18
    else:
        base = 0.21
    return float(np.clip(base / stay_factor, 0.02, 0.65))


def generate_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    records: list[tuple[str, int, int, str]] = []

    for site_index in range(N_SYNTHETIC_SITES):
        site_code = f"SYNTH_{site_index + 1:02d}"
        demand_factor = float(rng.lognormal(mean=0.0, sigma=0.25))
        stay_factor = float(rng.uniform(0.80, 1.35))
        occupied = int(rng.integers(0, 3))

        for day_index in range(N_DAYS):
            day = START_DATE + pd.Timedelta(days=day_index)
            day_factor = float(rng.uniform(0.75, 1.25))

            for step in range(24 * 60 // SAMPLE_MINUTES):
                timestamp = day + pd.Timedelta(minutes=SAMPLE_MINUTES * step)
                hour = timestamp.hour + timestamp.minute / 60.0
                weekend = timestamp.weekday() >= 5

                # Record the observed occupancy at this timestamp.
                records.append(
                    (
                        site_code,
                        4,
                        int(occupied),
                        timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    )
                )

                # Simulate departures first, then arrivals, for the next 30 minutes.
                departures = int(
                    rng.binomial(occupied, departure_probability(hour, stay_factor))
                )
                after_departures = occupied - departures
                free_after_departures = 4 - after_departures
                arrivals = int(
                    rng.binomial(
                        free_after_departures,
                        arrival_probability(hour, weekend, demand_factor, day_factor),
                    )
                )
                occupied = min(4, after_departures + arrivals)

    frame = pd.DataFrame(
        records,
        columns=["SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"],
    )
    return frame


def build_training_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Synthetic dataset is missing columns: {sorted(missing)}")

    data = frame.copy()
    data["ts"] = pd.to_datetime(data["LastUpdated"], errors="coerce")
    data = data.dropna(subset=["ts", "SystemCodeNumber", "Capacity", "Occupancy"])
    data = data[data["Capacity"] > 0].copy()
    data["occ_rate"] = np.clip(data["Occupancy"] / data["Capacity"], 0.0, 1.0)
    data = data.sort_values(["SystemCodeNumber", "ts"]).reset_index(drop=True)

    records = []
    for site_code, group in data.groupby("SystemCodeNumber", sort=False):
        group = group.reset_index(drop=True)
        for index in range(1, len(group) - 1):
            dt_previous = (
                group["ts"].iloc[index] - group["ts"].iloc[index - 1]
            ).total_seconds() / 60.0
            dt_next = (
                group["ts"].iloc[index + 1] - group["ts"].iloc[index]
            ).total_seconds() / 60.0

            if not (20.0 <= dt_previous <= 45.0):
                continue
            if not (25.0 <= dt_next <= 35.0):
                continue

            current_occupancy = float(group["occ_rate"].iloc[index])
            previous_occupancy = float(group["occ_rate"].iloc[index - 1])
            next_occupancy = float(group["occ_rate"].iloc[index + 1])
            current_time = group["ts"].iloc[index]
            change_30m = (current_occupancy - previous_occupancy) * (
                30.0 / dt_previous
            )
            weekday = int(current_time.weekday())

            records.append(
                {
                    "site": site_code,
                    "date": current_time.date(),
                    "current_ts": current_time,
                    "target_ts": group["ts"].iloc[index + 1],
                    "occ_rate_now": current_occupancy,
                    "occ_change_30m": change_30m,
                    "hour_of_day": current_time.hour + current_time.minute / 60.0,
                    "day_of_week": weekday,
                    "is_weekend": int(weekday >= 5),
                    "target_occ_next": next_occupancy,
                    "target_delta": next_occupancy - current_occupancy,
                }
            )

    result = pd.DataFrame(records)
    if result.empty:
        raise ValueError("No 30-minute training pairs were generated.")
    return result


def train_models(pairs: pd.DataFrame) -> dict:
    unique_dates = sorted(pairs["date"].unique())
    if len(unique_dates) < 2:
        raise ValueError("Not enough dates for chronological train/test split.")

    cutoff_date = unique_dates[int(len(unique_dates) * 0.80)]
    test_start = pd.Timestamp(cutoff_date)

    train = pairs[
        (pairs["current_ts"] < test_start)
        & (pairs["target_ts"] < test_start)
    ].copy()
    test = pairs[pairs["current_ts"] >= test_start].copy()
    if train.empty or test.empty:
        raise ValueError("Training or testing partition is empty.")

    y_train_class = (train["target_occ_next"].to_numpy() >= FULL_THRESHOLD).astype(int)
    y_test_class = (test["target_occ_next"].to_numpy() >= FULL_THRESHOLD).astype(int)
    if len(np.unique(y_train_class)) != 2:
        raise ValueError("Training partition must contain both full and not-full examples.")
    if len(np.unique(y_test_class)) != 2:
        raise ValueError("Testing partition must contain both full and not-full examples.")

    x_train = train[FEATURE_NAMES].to_numpy()
    x_test = test[FEATURE_NAMES].to_numpy()
    y_train_delta = train["target_delta"].to_numpy()
    y_test_current = test["occ_rate_now"].to_numpy()
    y_test_future = test["target_occ_next"].to_numpy()

    regressor = RandomForestRegressor(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    regressor.fit(x_train, y_train_delta)
    classifier.fit(x_train, y_train_class)

    predicted_delta = regressor.predict(x_test)
    predicted_occupancy = np.clip(y_test_current + predicted_delta, 0.0, 1.0)
    fullness_probability = classifier.predict_proba(x_test)[:, 1]
    predicted_class = (fullness_probability >= 0.5).astype(int)

    metrics = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "cutoff_date": str(cutoff_date),
        "mae_pct": round(mean_absolute_error(y_test_future, predicted_occupancy) * 100.0, 2),
        "rmse_pct": round(np.sqrt(mean_squared_error(y_test_future, predicted_occupancy)) * 100.0, 2),
        "r2": round(r2_score(y_test_future, predicted_occupancy), 4),
        "cls_acc_pct": round(accuracy_score(y_test_class, predicted_class) * 100.0, 2),
        "cls_prec_pct": round(precision_score(y_test_class, predicted_class, zero_division=0) * 100.0, 2),
        "cls_rec_pct": round(recall_score(y_test_class, predicted_class, zero_division=0) * 100.0, 2),
        "cls_f1": round(f1_score(y_test_class, predicted_class, zero_division=0), 3),
        "cls_auc": round(roc_auc_score(y_test_class, fullness_probability), 4),
        "brier": round(brier_score_loss(y_test_class, fullness_probability), 4),
        "train_full_examples": int(y_train_class.sum()),
        "test_full_examples": int(y_test_class.sum()),
    }

    hour_bounds = [
        round(float(train["hour_of_day"].min()), 2),
        round(float(train["hour_of_day"].max()), 2),
    ]
    change_bounds = [
        round(float(np.percentile(train["occ_change_30m"], 1)), 4),
        round(float(np.percentile(train["occ_change_30m"], 99)), 4),
    ]

    bundle = {
        "schema_version": 2,
        "horizon_minutes": HORIZON_MINUTES,
        "full_threshold": FULL_THRESHOLD,
        "features": FEATURE_NAMES,
        "regressor": regressor,
        "classifier": classifier,
        "reg_mode": "delta",
        "hour_bounds": hour_bounds,
        "change_bounds": change_bounds,
        "metrics": metrics,
        "training_data_type": "SYNTHETIC_FOUR_BAY_SIMULATION",
        "synthetic_data_warning": (
            "This model was trained on simulated four-bay parking scenarios. "
            "Metrics describe the synthetic test split only, not real-world performance."
        ),
        "random_seed": RANDOM_SEED,
    }
    return bundle


def main() -> None:
    print("=== Synthetic Four-Bay Parking AI: Generate + Train ===")
    print("NOTICE: This is simulated data, not real sensor or parking-site data.")

    dataset = generate_dataset()
    dataset.to_csv(DATA_FILE, index=False)
    print(f"Synthetic dataset saved: {DATA_FILE}")
    print(f"Rows: {len(dataset):,} | Synthetic sites: {N_SYNTHETIC_SITES} | Bays/site: 4")
    print(f"Date range: {dataset['LastUpdated'].min()} to {dataset['LastUpdated'].max()}")

    pairs = build_training_pairs(dataset)
    model_bundle = train_models(pairs)
    joblib.dump(model_bundle, MODEL_FILE, compress=3)

    metrics = model_bundle["metrics"]
    print("\n=== Synthetic Model Training Complete ===")
    print(f"Horizon: {HORIZON_MINUTES} minutes | Full threshold: {FULL_THRESHOLD:.0%} (4/4 bays)")
    print(f"Training pairs: {len(pairs):,} | Train: {metrics['train_rows']:,} | Test: {metrics['test_rows']:,}")
    print(f"Hour bounds: {model_bundle['hour_bounds']} | Change bounds: {model_bundle['change_bounds']}")
    print(f"Regression MAE: {metrics['mae_pct']}% | RMSE: {metrics['rmse_pct']}% | R2: {metrics['r2']}")
    print(
        "Classification: "
        f"Accuracy={metrics['cls_acc_pct']}% | Precision={metrics['cls_prec_pct']}% | "
        f"Recall={metrics['cls_rec_pct']}% | F1={metrics['cls_f1']} | "
        f"AUC={metrics['cls_auc']} | Brier={metrics['brier']}"
    )
    print(f"Saved Stage-2-compatible model: {MODEL_FILE}")
    print("\nIMPORTANT: Do not present these synthetic metrics as validation on real parking data.")
    print("The live application must still collect real occupancy history before its history feature is READY.")


if __name__ == "__main__":
    main()
