import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    mean_absolute_error, mean_squared_error
)

from src.data_loader import load_fd001, get_sensor_columns
from src.featurize import make_training_table, build_labels_rul_and_binary, feature_columns

ARTIFACT_DIR = "models"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def main():
    # --- Load data ---
    train, test = load_fd001()
    sensors = get_sensor_columns(train)

    # --- Feature engineering ---
    trainX = make_training_table(train, sensors, windows=(5, 20))
    testX = make_training_table(test, sensors, windows=(5, 20))

    # --- Labels ---
    HORIZON = 30
    y_train_bin, y_train_rul = build_labels_rul_and_binary(trainX, horizon=HORIZON)
    y_test_bin, y_test_rul = build_labels_rul_and_binary(testX, horizon=HORIZON)

    # --- Features ---
    feats = feature_columns(trainX)
    X_train = trainX[feats].values
    X_test = testX[feats].values

    # --- Binary classification: Will it fail within 30 cycles? ---
    clf = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    clf.fit(X_train, y_train_bin)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # --- Regression: Predict Remaining Useful Life (RUL) ---
    reg = GradientBoostingRegressor(random_state=42)
    reg.fit(X_train, y_train_rul)
    y_pred_rul = reg.predict(X_test)

    # --- Metrics ---
    roc = roc_auc_score(y_test_bin, y_proba)
    ap = average_precision_score(y_test_bin, y_proba)
    mae = mean_absolute_error(y_test_rul, y_pred_rul)

    # Compute RMSE safely for all sklearn versions
    try:
        rmse = mean_squared_error(y_test_rul, y_pred_rul, squared=False)
    except TypeError:
        rmse = np.sqrt(mean_squared_error(y_test_rul, y_pred_rul))

    print(f"[CLASSIFIER] ROC-AUC = {roc:.3f} | AP = {ap:.3f}")
    print(f"[REGRESSOR]  MAE = {mae:.2f} | RMSE = {rmse:.2f}")

    # --- Save models ---
    joblib.dump(clf, os.path.join(ARTIFACT_DIR, "classifier.joblib"))
    joblib.dump(reg, os.path.join(ARTIFACT_DIR, "regressor.joblib"))

    # --- Save metadata ---
    meta = {"horizon": HORIZON, "features": feats, "sensors": sensors}
    with open(os.path.join(ARTIFACT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # --- Save scorecard ---
    scorecard = {
        "classifier_roc_auc": float(roc),
        "classifier_avg_precision": float(ap),
        "regressor_mae": float(mae),
        "regressor_rmse": float(rmse),
    }
    with open(os.path.join(ARTIFACT_DIR, "scores.json"), "w") as f:
        json.dump(scorecard, f, indent=2)


if __name__ == "__main__":
    main()
