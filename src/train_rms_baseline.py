from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix


FEATURES_PATH = Path("data/processed/features_clean.csv")
OUT_PATH = Path("outputs/rms_baseline_results.csv")

THRESHOLD_PERCENTILE = 95


def main():
    df = pd.read_csv(FEATURES_PATH)

    train_df = df[df["file_id"] == "0D"].copy()
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    threshold = float(np.percentile(train_df["rms"], THRESHOLD_PERCENTILE))

    print("RMS baseline")
    print(f"Threshold percentile: {THRESHOLD_PERCENTILE}")
    print(f"RMS threshold: {threshold:.8f}")

    test_df["anomaly_score"] = test_df["rms"]
    test_df["prediction"] = (test_df["rms"] > threshold).astype(int)
    test_df["prediction_name"] = np.where(
        test_df["prediction"] == 1,
        "abnormal",
        "normal",
    )

    y_true = test_df["label"].to_numpy()
    y_pred = test_df["prediction"].to_numpy()

    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["normal", "abnormal"],
    ))

    print("\nResults by file:")
    summary = (
        test_df
        .groupby("file_id")
        .agg(
            true_label=("label_name", "first"),
            windows=("prediction", "count"),
            predicted_abnormal_rate=("prediction", "mean"),
            mean_rms=("rms", "mean"),
            median_rms=("rms", "median"),
            max_rms=("rms", "max"),
        )
    )

    print(summary)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved results to: {OUT_PATH}")


if __name__ == "__main__":
    main()