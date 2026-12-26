import os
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

# ==================== CONFIGURATION ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "dataset.csv")
MODEL_FILE = os.path.join(BASE_DIR, "parking_model.pkl")

HORIZON_MINUTES = 30
FULL_THRESHOLD = 0.80
FEATURE_NAMES = [
    "occ_rate_now",
    "occ_change_30m",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
]

# ==================== LOAD & CLEAN DATASET ====================
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Missing {DATA_FILE}. Place Birmingham dataset.csv in the same folder.")

df = pd.read_csv(DATA_FILE)
required_cols = {"SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

df["ts"] = pd.to_datetime(df["LastUpdated"], errors="coerce")
df = df.dropna(subset=["ts", "SystemCodeNumber", "Capacity", "Occupancy"]).copy()
df = df[df["Capacity"] > 0].copy()
df["occ_rate"] = np.clip(df["Occupancy"] / df["Capacity"], 0.0, 1.0)
df = df.sort_values(["SystemCodeNumber", "ts"]).reset_index(drop=True)

# ==================== BUILD 30-MIN PAIRS (IMPROVEMENTS A & B) ====================
records = []
for sys_code, g in df.groupby("SystemCodeNumber", sort=False):
    g = g.reset_index(drop=True)
    for i in range(1, len(g) - 1):
        dt_prev = (g["ts"].iloc[i] - g["ts"].iloc[i - 1]).total_seconds() / 60.0
        dt_next = (g["ts"].iloc[i + 1] - g["ts"].iloc[i]).total_seconds() / 60.0

        # Improvement A: tighten target horizon to ~25-35 min (median ~30 min)
        if not (20.0 <= dt_prev <= 45.0) or not (25.0 <= dt_next <= 35.0):
            continue

        occ_now = float(g["occ_rate"].iloc[i])
        occ_prev = float(g["occ_rate"].iloc[i - 1])
        occ_next = float(g["occ_rate"].iloc[i + 1])
        occ_change_30m = (occ_now - occ_prev) * (30.0 / dt_prev)

        ts_now = g["ts"].iloc[i]
        hour_of_day = ts_now.hour + ts_now.minute / 60.0
        day_of_week = ts_now.weekday()
        is_weekend = int(day_of_week >= 5)

        records.append({
            "SystemCodeNumber": sys_code,
            "date": ts_now.date(),
            "current_ts": ts_now,
            "target_ts": g["ts"].iloc[i + 1],
            "occ_rate_now": occ_now,
            "occ_change_30m": occ_change_30m,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "target_occ_next": occ_next,
            "target_delta": occ_next - occ_now,
        })

fdf = pd.DataFrame(records)
if fdf.empty:
    raise ValueError("No valid training pairs were constructed from dataset.csv.")

# ==================== LEAK-FREE CHRONOLOGICAL 80/20 SPLIT ====================
unique_dates = sorted(fdf["date"].unique())

if len(unique_dates) < 2:
    raise ValueError("Not enough observation dates for chronological splitting.")

cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
test_start = pd.Timestamp(cutoff_date)

train_df = fdf[
    (fdf["current_ts"] < test_start) &
    (fdf["target_ts"] < test_start)
].copy()

test_df = fdf[
    fdf["current_ts"] >= test_start
].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

y_train_cls = (train_df["target_occ_next"].to_numpy() >= FULL_THRESHOLD).astype(int)
y_test_cls = (test_df["target_occ_next"].to_numpy() >= FULL_THRESHOLD).astype(int)

if len(np.unique(y_train_cls)) != 2:
    raise ValueError("Training data must contain both classes: 0 and 1.")

if len(np.unique(y_test_cls)) != 2:
    raise ValueError("Testing data must contain both classes: 0 and 1.")

X_train = train_df[FEATURE_NAMES].to_numpy()
X_test = test_df[FEATURE_NAMES].to_numpy()
y_train_reg = train_df["target_delta"].to_numpy()
y_test_occ_now = test_df["occ_rate_now"].to_numpy()
y_test_occ_next = test_df["target_occ_next"].to_numpy()

# ==================== TRAIN STAGE 2 MODELS ====================
regressor = RandomForestRegressor(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
regressor.fit(X_train, y_train_reg)

classifier = RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
classifier.fit(X_train, y_train_cls)

# ==================== EVALUATE ====================
pred_delta = regressor.predict(X_test)
pred_occ_next = np.clip(y_test_occ_now + pred_delta, 0.0, 1.0)

mae_pct = round(mean_absolute_error(y_test_occ_next, pred_occ_next) * 100.0, 2)
rmse_pct = round(np.sqrt(mean_squared_error(y_test_occ_next, pred_occ_next)) * 100.0, 2)
r2 = round(r2_score(y_test_occ_next, pred_occ_next), 4)

prob_full = classifier.predict_proba(X_test)[:, 1]
pred_cls = (prob_full >= 0.5).astype(int)

acc = round(accuracy_score(y_test_cls, pred_cls) * 100.0, 2)
prec = round(precision_score(y_test_cls, pred_cls) * 100.0, 2)
rec = round(recall_score(y_test_cls, pred_cls) * 100.0, 2)
f1 = round(f1_score(y_test_cls, pred_cls), 3)
auc = round(roc_auc_score(y_test_cls, prob_full), 4)
brier = round(brier_score_loss(y_test_cls, prob_full), 4)

hour_bounds = [round(float(train_df["hour_of_day"].min()), 2), round(float(train_df["hour_of_day"].max()), 2)]
change_bounds = [
    round(float(np.percentile(train_df["occ_change_30m"], 1)), 4),
    round(float(np.percentile(train_df["occ_change_30m"], 99)), 4),
]

metrics = {
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "cutoff_date": str(cutoff_date),
    "mae_pct": mae_pct,
    "rmse_pct": rmse_pct,
    "r2": r2,
    "cls_acc_pct": acc,
    "cls_prec_pct": prec,
    "cls_rec_pct": rec,
    "cls_f1": f1,
    "cls_auc": auc,
    "brier": brier,
}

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
}

joblib.dump(bundle, MODEL_FILE, compress=3)

print("=== Stage 2 Training Complete ===")
print(f"Eligible pairs : {len(fdf):,} | Train: {len(train_df):,} | Test: {len(test_df):,}")
print(f"Test start date: {cutoff_date}")
print(f"Hour bounds    : {hour_bounds} | Change bounds: {change_bounds}")
print(f"Regression     : MAE={mae_pct}% | RMSE={rmse_pct}% | R2={r2}")
print(f"Classification : Acc={acc}% | Prec={prec}% | Rec={rec}% | F1={f1} | AUC={auc} | Brier={brier}")
print(f"Saved bundle   : {MODEL_FILE}")
