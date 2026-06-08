from pathlib import Path
import pickle

import numpy as np
import pandas as pd


FEATURES_PATH = Path("data/processed/features_clean.csv")
MODEL_PATH = Path("outputs/models/final_kmeans_model.pkl")
OUT_PATH = Path("outputs/demo_stream_results.csv")


# Demo timing
SECONDS_PER_WINDOW = 1

# Cutoff for inactive machine readings
INACTIVE_RMS_THRESHOLD = 0.0008

# Smoothing setup for alarms
SMOOTHING_WINDOW = 3
SMOOTHING_REQUIRED_ALARMS = 2


def nearest_cluster_distance(model, X):
    """
    Gets distance to the closest K-means cluster.
    Bigger distance means more abnormal.
    """
    distances = model.transform(X)
    return np.min(distances, axis=1)


def load_model_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def sample_windows(df, file_id, n, random_state):
    subset = df[df["file_id"] == file_id].copy()

    if len(subset) < n:
        return subset.sample(n=n, replace=True, random_state=random_state)

    return subset.sample(n=n, replace=False, random_state=random_state)


def build_demo_sequence(df):
    """
    Makes a fake live stream using real windows.

    Inactive data is made by lowering vibration values.
    Active data uses normal and fault examples from the dataset.
    """
    rng = np.random.default_rng(42)

    # Fake inactive section
    inactive = sample_windows(df, "0E", 10, random_state=1)
    inactive = inactive.copy()
    inactive["demo_stage"] = "inactive"

    inactive["rms"] = rng.uniform(0.00005, 0.0003, size=len(inactive))
    inactive["std"] = inactive["rms"]
    inactive["max_abs"] = inactive["rms"] * 2
    inactive["peak_to_peak"] = inactive["rms"] * 4

    # Active sections from real data
    normal_1 = sample_windows(df, "0E", 15, random_state=2)
    normal_1 = normal_1.copy()
    normal_1["demo_stage"] = "normal_active"

    weak_fault = sample_windows(df, "1E", 15, random_state=3)
    weak_fault = weak_fault.copy()
    weak_fault["demo_stage"] = "weak_unbalance"

    medium_fault = sample_windows(df, "2E", 15, random_state=4)
    medium_fault = medium_fault.copy()
    medium_fault["demo_stage"] = "medium_unbalance"

    strong_fault = sample_windows(df, "4E", 15, random_state=5)
    strong_fault = strong_fault.copy()
    strong_fault["demo_stage"] = "strong_unbalance"

    normal_2 = sample_windows(df, "0E", 10, random_state=6)
    normal_2 = normal_2.copy()
    normal_2["demo_stage"] = "normal_recovery"

    demo = pd.concat(
        [
            inactive,
            normal_1,
            weak_fault,
            medium_fault,
            strong_fault,
            normal_2,
        ],
        ignore_index=True,
    )

    demo["demo_time_s"] = np.arange(len(demo)) * SECONDS_PER_WINDOW

    return demo


def classify_demo_window(row, bundle):
    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_cols = bundle["feature_cols"]

    # First check if machine is inactive
    if row["rms"] < INACTIVE_RMS_THRESHOLD:
        return {
            "activity_state": "inactive",
            "anomaly_score": np.nan,
            "threshold": threshold,
            "raw_prediction": 0,
            "raw_output": "INACTIVE_NORMAL",
        }

    # Run model if machine is active
    x = row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x)

    score = float(nearest_cluster_distance(model, x_scaled)[0])
    is_abnormal = score > threshold

    return {
        "activity_state": "active",
        "anomaly_score": score,
        "threshold": threshold,
        "raw_prediction": int(is_abnormal),
        "raw_output": "NOT_NORMAL" if is_abnormal else "NORMAL",
    }


def apply_alarm_smoothing(results_df):
    """
    Smooths the alarm output.

    This avoids calling an alarm from just one bad window.
    """
    rolling_buffer = []

    smoothed_predictions = []
    smoothed_outputs = []

    for _, row in results_df.iterrows():
        if row["activity_state"] == "inactive":
            rolling_buffer = []
            smoothed_predictions.append(0)
            smoothed_outputs.append("INACTIVE_NORMAL")
            continue

        raw_pred = int(row["raw_prediction"])
        rolling_buffer.append(raw_pred)

        if len(rolling_buffer) > SMOOTHING_WINDOW:
            rolling_buffer.pop(0)

        alarm_count = sum(rolling_buffer)
        smoothed_alarm = alarm_count >= SMOOTHING_REQUIRED_ALARMS

        smoothed_predictions.append(int(smoothed_alarm))
        smoothed_outputs.append("NOT_NORMAL" if smoothed_alarm else "NORMAL")

    results_df["smoothed_prediction"] = smoothed_predictions
    results_df["smoothed_output"] = smoothed_outputs

    return results_df


def print_stream_table(results_df):
    print("\nStarting simulated vibration stream...\n")

    print(
        f"{'time':>5} | {'stage':<18} | {'activity':<8} | "
        f"{'score':>9} | {'threshold':>9} | {'raw':<16} | {'smoothed'}"
    )
    print("-" * 105)

    for _, row in results_df.iterrows():
        score_str = (
            "N/A"
            if pd.isna(row["anomaly_score"])
            else f"{row['anomaly_score']:.3f}"
        )

        print(
            f"{int(row['demo_time_s']):>5}s | "
            f"{row['demo_stage']:<18} | "
            f"{row['activity_state']:<8} | "
            f"{score_str:>9} | "
            f"{row['threshold']:>9.3f} | "
            f"{row['raw_output']:<16} | "
            f"{row['smoothed_output']}"
        )


def print_summary(results_df):
    print("\nRaw output summary by stage:")
    print(
        results_df
        .groupby("demo_stage")["raw_output"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
    )

    print("\nSmoothed output summary by stage:")
    print(
        results_df
        .groupby("demo_stage")["smoothed_output"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
    )


def main():
    df = pd.read_csv(FEATURES_PATH)
    bundle = load_model_bundle()

    demo = build_demo_sequence(df)

    results = []

    for _, row in demo.iterrows():
        classification = classify_demo_window(row, bundle)

        results.append({
            **row.to_dict(),
            **classification,
        })

    results_df = pd.DataFrame(results)
    results_df = apply_alarm_smoothing(results_df)

    print_stream_table(results_df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUT_PATH, index=False)

    print("\nSaved demo stream results to:")
    print(OUT_PATH)

    print_summary(results_df)


if __name__ == "__main__":
    main()