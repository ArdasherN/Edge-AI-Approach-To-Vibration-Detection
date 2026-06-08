from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES_PATH = Path("data/processed/features_clean.csv")

OUT_RAW = Path("outputs/feature_set_sweep_raw.csv")
OUT_SUMMARY = Path("outputs/feature_set_sweep_summary.csv")

N_CLUSTERS = 32
THRESHOLD_PERCENTILE = 95

# multiple runs 
SEEDS = [0, 1, 2, 3, 4, 5, 10, 20, 42, 99]


FEATURE_SETS = {
    "full_16": [
        "rms",
        "std",
        "max_abs",
        "peak_to_peak",
        "crest_factor",
        "kurtosis",
        "dominant_freq",
        "spectral_centroid",
        "spectral_entropy",
        "band_0_50",
        "band_50_100",
        "band_100_200",
        "band_200_400",
        "band_400_800",
        "band_800_1600",
        "band_1600_2048",
    ],

    "spectral_only_7": [
        "dominant_freq",
        "spectral_centroid",
        "spectral_entropy",
        "band_0_50",
        "band_50_100",
        "band_100_200",
        "band_200_400",
    ],

    "medium_8": [
        "rms",
        "crest_factor",
        "kurtosis",
        "spectral_entropy",
        "band_0_50",
        "band_50_100",
        "band_100_200",
        "band_200_400",
    ],

    "tiny_6": [
        "rms",
        "kurtosis",
        "spectral_entropy",
        "band_0_50",
        "band_100_200",
        "band_400_800",
    ],

    "time_only_6": [
        "rms",
        "std",
        "max_abs",
        "peak_to_peak",
        "crest_factor",
        "kurtosis",
    ],

    "rms_only": [
        "rms",
    ],
}


def nearest_cluster_distance(model, x):
    distances = model.transform(x)
    return np.min(distances, axis=1)


def estimate_model_bytes(n_features, n_clusters):
    # centers + scaler mean/std + threshold
    n_values = (n_clusters * n_features) + (2 * n_features) + 1

    return {
        "model_values": n_values,
        "float32_bytes": n_values * 4,
        "int16_bytes": n_values * 2,
        "int8_bytes": n_values,
    }


def evaluate_once(df, set_name, feature_cols, seed):
    train_df = df[df["file_id"] == "0D"].copy()
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    x_normal = train_df[feature_cols].to_numpy()
    x_test = test_df[feature_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    x_train, x_calib = train_test_split(
        x_normal,
        test_size=0.25,
        random_state=seed,
        shuffle=True,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_calib = scaler.transform(x_calib)
    x_test = scaler.transform(x_test)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=seed,
        n_init=10,
    )

    model.fit(x_train)

    calib_scores = nearest_cluster_distance(model, x_calib)
    threshold = float(np.percentile(calib_scores, THRESHOLD_PERCENTILE))

    test_scores = nearest_cluster_distance(model, x_test)
    y_pred = (test_scores > threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(y_test, y_pred)

    result_df = test_df.copy()
    result_df["prediction"] = y_pred

    by_file = (
        result_df
        .groupby("file_id")["prediction"]
        .mean()
        .to_dict()
    )

    size_est = estimate_model_bytes(len(feature_cols), N_CLUSTERS)

    return {
        "feature_set": set_name,
        "seed": seed,
        "n_features": len(feature_cols),
        "n_clusters": N_CLUSTERS,
        "threshold": threshold,
        "accuracy": accuracy,
        "abnormal_precision": precision,
        "abnormal_recall": recall,
        "abnormal_f1": f1,
        "false_alarm_0E": by_file.get("0E", np.nan),
        "detect_1E": by_file.get("1E", np.nan),
        "detect_2E": by_file.get("2E", np.nan),
        "detect_3E": by_file.get("3E", np.nan),
        "detect_4E": by_file.get("4E", np.nan),
        "model_values": size_est["model_values"],
        "float32_bytes": size_est["float32_bytes"],
        "int16_bytes": size_est["int16_bytes"],
        "int8_bytes": size_est["int8_bytes"],
    }


def main():
    df = pd.read_csv(FEATURES_PATH)

    raw_rows = []

    for set_name, feature_cols in FEATURE_SETS.items():
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for {set_name}: {missing}")

        print(f"\nFeature set: {set_name} ({len(feature_cols)} features)")

        for seed in SEEDS:
            print(f"  seed {seed}")

            row = evaluate_once(
                df=df,
                set_name=set_name,
                feature_cols=feature_cols,
                seed=seed,
            )

            raw_rows.append(row)

    raw = pd.DataFrame(raw_rows)

    # summarize across seeds
    summary = (
        raw
        .groupby("feature_set")
        .agg(
            n_features=("n_features", "first"),
            n_clusters=("n_clusters", "first"),
            float32_bytes=("float32_bytes", "first"),
            int16_bytes=("int16_bytes", "first"),
            int8_bytes=("int8_bytes", "first"),

            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),

            f1_mean=("abnormal_f1", "mean"),
            f1_std=("abnormal_f1", "std"),

            precision_mean=("abnormal_precision", "mean"),
            recall_mean=("abnormal_recall", "mean"),

            false_alarm_0E_mean=("false_alarm_0E", "mean"),
            false_alarm_0E_std=("false_alarm_0E", "std"),

            detect_1E_mean=("detect_1E", "mean"),
            detect_2E_mean=("detect_2E", "mean"),
            detect_3E_mean=("detect_3E", "mean"),
            detect_4E_mean=("detect_4E", "mean"),
        )
        .reset_index()
    )

    summary = summary.sort_values(
        by=["f1_mean", "false_alarm_0E_mean"],
        ascending=[False, True],
    )

    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

    raw.to_csv(OUT_RAW, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print("\nSummary across seeds:")
    print(summary.to_string(index=False))

    print("\nSaved:")
    print(OUT_RAW)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()