from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES_PATH = Path("data/processed/features_clean.csv")

RANDOM_STATE = 42

CLUSTER_OPTIONS = [4, 8, 16, 32]
THRESHOLD_PERCENTILES = [90, 95, 97.5, 99]

METADATA_COLUMNS = [
    "file_id",
    "condition",
    "split",
    "label",
    "label_name",
    "window_index",
]

EXCLUDE_FROM_MODEL = METADATA_COLUMNS + [
    "rpm_mean",
    "rpm_std",
]


def nearest_cluster_distance(model, X):
    distances = model.transform(X)
    return np.min(distances, axis=1)


def evaluate_one_setting(df, feature_cols, n_clusters, threshold_percentile):
    normal_dev = df[df["file_id"] == "0D"].copy()
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    X_normal = normal_dev[feature_cols].to_numpy()
    X_test = test_df[feature_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    X_train, X_calib = train_test_split(
        X_normal,
        test_size=0.25,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_calib_scaled = scaler.transform(X_calib)
    X_test_scaled = scaler.transform(X_test)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    model.fit(X_train_scaled)

    calib_scores = nearest_cluster_distance(model, X_calib_scaled)
    threshold = float(np.percentile(calib_scores, threshold_percentile))

    test_scores = nearest_cluster_distance(model, X_test_scaled)
    y_pred = (test_scores > threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(y_test, y_pred)

    test_results = test_df.copy()
    test_results["prediction"] = y_pred
    test_results["anomaly_score"] = test_scores

    by_file = (
        test_results
        .groupby("file_id")["prediction"]
        .mean()
        .to_dict()
    )

    return {
        "n_clusters": n_clusters,
        "threshold_percentile": threshold_percentile,
        "threshold": threshold,
        "accuracy": accuracy,
        "abnormal_precision": precision,
        "abnormal_recall": recall,
        "abnormal_f1": f1,
        "false_alarm_rate_0E": by_file.get("0E", np.nan),
        "detect_rate_1E": by_file.get("1E", np.nan),
        "detect_rate_2E": by_file.get("2E", np.nan),
        "detect_rate_3E": by_file.get("3E", np.nan),
        "detect_rate_4E": by_file.get("4E", np.nan),
    }


def main():
    df = pd.read_csv(FEATURES_PATH)

    feature_cols = [
        col for col in df.columns
        if col not in EXCLUDE_FROM_MODEL
    ]

    print("Using features:")
    for col in feature_cols:
        print(f"  - {col}")

    rows = []

    for n_clusters in CLUSTER_OPTIONS:
        for threshold_percentile in THRESHOLD_PERCENTILES:
            print(
                f"Testing clusters={n_clusters}, "
                f"threshold p{threshold_percentile}"
            )

            result = evaluate_one_setting(
                df=df,
                feature_cols=feature_cols,
                n_clusters=n_clusters,
                threshold_percentile=threshold_percentile,
            )

            rows.append(result)

    results = pd.DataFrame(rows)

    out_path = Path("outputs/kmeans_sweep_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)

    print("\nSweep results:")
    print(
        results.sort_values(
            by=["abnormal_f1", "false_alarm_rate_0E"],
            ascending=[False, True],
        ).to_string(index=False)
    )

    print(f"\nSaved sweep results to: {out_path}")


if __name__ == "__main__":
    main()