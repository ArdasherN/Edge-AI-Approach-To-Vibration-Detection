from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES_PATH = Path("data/processed/features_clean.csv")

MODEL_PATH = Path("outputs/models/final_kmeans_model.pkl")
RESULTS_PATH = Path("outputs/final_model_test_results.csv")

RANDOM_STATE = 42

N_CLUSTERS = 32
THRESHOLD_PERCENTILE = 95

FEATURE_COLS = [
    "dominant_freq",
    "spectral_centroid",
    "spectral_entropy",
    "band_0_50",
    "band_50_100",
    "band_100_200",
    "band_200_400",
]


def nearest_cluster_distance(model, x):
    distances = model.transform(x)
    return np.min(distances, axis=1)


def main():
    df = pd.read_csv(FEATURES_PATH)

    train_df = df[df["file_id"] == "0D"].copy()
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    x_normal = train_df[FEATURE_COLS].to_numpy()
    x_test = test_df[FEATURE_COLS].to_numpy()
    y_test = test_df["label"].to_numpy()

    x_train, x_calib = train_test_split(
        x_normal,
        test_size=0.25,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_calib = scaler.transform(x_calib)
    x_test = scaler.transform(x_test)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    print("Training final model...")
    print(f"features: {len(FEATURE_COLS)}")
    print(f"clusters: {N_CLUSTERS}")

    model.fit(x_train)

    calib_scores = nearest_cluster_distance(model, x_calib)
    threshold = float(np.percentile(calib_scores, THRESHOLD_PERCENTILE))

    test_scores = nearest_cluster_distance(model, x_test)
    y_pred = (test_scores > threshold).astype(int)

    results_df = test_df.copy()
    results_df["anomaly_score"] = test_scores
    results_df["prediction"] = y_pred
    results_df["prediction_name"] = np.where(y_pred == 1, "abnormal", "normal")

    print(f"\nThreshold p{THRESHOLD_PERCENTILE}: {threshold:.6f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["normal", "abnormal"],
    ))

    print("\nResults by file:")
    summary = (
        results_df
        .groupby("file_id")
        .agg(
            true_label=("label_name", "first"),
            windows=("prediction", "count"),
            predicted_abnormal_rate=("prediction", "mean"),
            mean_score=("anomaly_score", "mean"),
            median_score=("anomaly_score", "median"),
        )
    )
    print(summary)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "scaler": scaler,
        "model": model,
        "threshold": threshold,
        "feature_cols": FEATURE_COLS,
        "n_clusters": N_CLUSTERS,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "model_name": "spectral_only_7",
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nSaved:")
    print(MODEL_PATH)
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()