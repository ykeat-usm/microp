import csv
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURE_NAMES = [
    "occupied_bays",
    "available_spaces",
    "arrival_rate",     # cars per minute
    "departure_rate",   # cars per minute
    "hour_of_day",      # 0 to 23
    "day_of_week",      # 0=Mon to 6=Sun
]
CLASSES = ["LOW RISK", "MEDIUM RISK", "HIGH RISK", "FULL"]

def generate_dataset(n_samples=1200, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []

    for _ in range(n_samples):
        occupied = int(rng.integers(0, 5))  # 0..4 bays
        available = 4 - occupied
        hour = int(rng.integers(0, 24))
        day = int(rng.integers(0, 7))

        # Weekday morning/lunch/evening rush or weekend afternoon crowd
        is_peak = (day < 5 and hour in (8, 9, 10, 12, 13, 17, 18, 19)) or (
            day >= 5 and hour in (11, 12, 13, 14, 15, 16, 17, 18, 19)
        )
        arr_rate = float(rng.uniform(0.15, 0.70) if is_peak else rng.uniform(0.0, 0.30))
        dep_rate = float(rng.uniform(0.0, 0.35))

        if occupied == 4:
            label = "FULL"
        else:
            # Simulated noisy outcome: expected occupancy over the next ~8-10 min
            time_effect = 0.55 if is_peak else -0.15
            noise = float(rng.normal(0.0, 0.60))
            future_occ = occupied + (arr_rate - dep_rate) * 8.0 + time_effect + noise

            if future_occ >= 3.8:
                label = "HIGH RISK"
            elif future_occ >= 2.5:
                label = "MEDIUM RISK"
            else:
                label = "LOW RISK"

        X.append([occupied, available, round(arr_rate, 3), round(dep_rate, 3), hour, day])
        y.append(label)

    with open("parking_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES + ["risk_label"])
        for row, label in zip(X, y):
            writer.writerow(row + [label])

    return np.array(X), np.array(y)

def naive_occupancy_only(row):
    occ = row[0]
    if occ == 4:
        return "FULL"
    if occ == 3:
        return "HIGH RISK"
    if occ == 2:
        return "MEDIUM RISK"
    return "LOW RISK"

if __name__ == "__main__":
    X, y = generate_dataset(n_samples=1200)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_base = np.array([naive_occupancy_only(r) for r in X_test])

    print("=== MODEL EVALUATION (UNSEEN 20% TEST DATA) ===")
    print(f"Simple Occupancy-Only Rule Accuracy : {accuracy_score(y_test, y_base) * 100:.1f}%")
    print(f"Trained Decision Tree ML Accuracy   : {accuracy_score(y_test, y_pred) * 100:.1f}%\n")

    print("=== CONFUSION MATRIX (Rows=Actual, Cols=Predicted) ===")
    print("Order:", CLASSES)
    print(confusion_matrix(y_test, y_pred, labels=CLASSES), "\n")

    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, labels=CLASSES, zero_division=0))

    print("=== FEATURE IMPORTANCE ===")
    for name, score in zip(FEATURE_NAMES, clf.feature_importances_):
        print(f"  {name:18s}: {score * 100:.1f}%")

    print("\n=== LEARNED DECISION TREE RULES ===")
    print(export_text(clf, feature_names=FEATURE_NAMES))

    joblib.dump({"model": clf, "features": FEATURE_NAMES, "classes": CLASSES}, "parking_model.pkl")
    print("Saved trained model -> parking_model.pkl")
    print("Saved training data -> parking_history.csv")
