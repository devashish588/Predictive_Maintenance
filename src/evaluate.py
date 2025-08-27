import json
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import load_fd001, get_sensor_columns
from src.featurize import make_training_table, build_labels_rul_and_binary


def main():
    # --- Load test data ---
    train, test = load_fd001()
    sensors = get_sensor_columns(test)
    testX = make_training_table(test, sensors, windows=(5, 20))
    y_test_bin, y_test_rul = build_labels_rul_and_binary(testX, horizon=30)

    # --- Load trained models + metadata ---
    clf = joblib.load("models/classifier.joblib")
    reg = joblib.load("models/regressor.joblib")
    with open("models/meta.json") as f:
        meta = json.load(f)

    feats = meta["features"]  # 🔑 use the *same feature list* as training

    # --- Align test features ---
    X_test = testX[feats].values

    # --- Predictions ---
    y_pred_bin = clf.predict(X_test)
    y_pred_rul = reg.predict(X_test)

    # --- Reports ---
    print("[CLASSIFIER] Report:")
    print(classification_report(y_test_bin, y_pred_bin, digits=4))

    print("[CLASSIFIER] Confusion matrix:")
    print(confusion_matrix(y_test_bin, y_pred_bin))

    print("[REGRESSOR] Sample predictions:")
    print(pd.DataFrame({
        "engine_id": testX["engine_id"].values[:10],
        "cycle": testX["cycle"].values[:10],
        "true_RUL": y_test_rul.values[:10],
        "pred_RUL": y_pred_rul[:10]
    }))


if __name__ == "__main__":
    main()
