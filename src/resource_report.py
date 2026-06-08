from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd


MODEL_PATH = Path("outputs/models/final_kmeans_model.pkl")
FEATURES_PATH = Path("data/processed/features_clean.csv")

OUT_CSV = Path("outputs/resource_report.csv")
OUT_TXT = Path("outputs/resource_summary.txt")


SAMPLE_RATE = 4096
WINDOW_SECONDS = 1
WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS


def bytes_to_kb(x):
    return x / 1024


def estimate_storage(n_values):
    return {
        "float32_bytes": n_values * 4,
        "int16_bytes": n_values * 2,
        "int8_bytes": n_values * 1,
    }


def nearest_cluster_distance(model, x):
    distances = model.transform(x)
    return np.min(distances, axis=1)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing feature file: {FEATURES_PATH}")

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_cols = bundle["feature_cols"]

    n_features = len(feature_cols)
    n_clusters = model.cluster_centers_.shape[0]

    print("Loaded model")
    print(f"features: {n_features}")
    print(f"clusters: {n_clusters}")
    print(f"threshold: {threshold:.4f}")

    # model parameter counts
    center_values = n_clusters * n_features
    scaler_values = n_features * 2       # mean + scale
    threshold_values = 1

    total_model_values = center_values + scaler_values + threshold_values

    # input/feature buffers
    raw_buffer_int16 = WINDOW_SIZE * 2
    raw_buffer_float32 = WINDOW_SIZE * 4

    feature_vector_float32 = n_features * 4
    feature_vector_int16 = n_features * 2
    feature_vector_int8 = n_features

    # rough fft temp buffer if using complex64
    fft_bins = WINDOW_SIZE // 2 + 1
    fft_temp_complex64 = fft_bins * 8

    rows = []

    def add_row(component, values, note=""):
        sizes = estimate_storage(values)
        rows.append({
            "component": component,
            "values": values,
            "float32_bytes": sizes["float32_bytes"],
            "int16_bytes": sizes["int16_bytes"],
            "int8_bytes": sizes["int8_bytes"],
            "note": note,
        })

    add_row(
        "kmeans_centers",
        center_values,
        "cluster centers only",
    )

    add_row(
        "scaler_params",
        scaler_values,
        "mean and scale for each feature",
    )

    add_row(
        "threshold",
        threshold_values,
        "one anomaly threshold",
    )

    add_row(
        "total_model_params",
        total_model_values,
        "centers + scaler + threshold",
    )

    report = pd.DataFrame(rows)

    print("\nModel storage estimate:")
    print(report.to_string(index=False))

    print("\nMain runtime buffers:")
    print(f"raw 1-sec buffer int16:   {raw_buffer_int16} bytes ({bytes_to_kb(raw_buffer_int16):.2f} KB)")
    print(f"raw 1-sec buffer float32: {raw_buffer_float32} bytes ({bytes_to_kb(raw_buffer_float32):.2f} KB)")
    print(f"feature vector float32:   {feature_vector_float32} bytes")
    print(f"feature vector int16:     {feature_vector_int16} bytes")
    print(f"feature vector int8:      {feature_vector_int8} bytes")
    print(f"FFT temp complex64 est.:  {fft_temp_complex64} bytes ({bytes_to_kb(fft_temp_complex64):.2f} KB)")

    # rough operations for one kmeans inference
    # for each center: subtract + square + add per feature
    distance_ops = n_clusters * n_features * 3
    compare_ops = n_clusters - 1

    print("\nRough K-means inference cost:")
    print(f"distance ops estimate: {distance_ops}")
    print(f"nearest-center comparisons: {compare_ops}")

    # quick desktop timing, feature-vector inference only
    df = pd.read_csv(FEATURES_PATH)
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    x = test_df[feature_cols].to_numpy()
    n_test = len(x)

    start = time.perf_counter()

    x_scaled = scaler.transform(x)
    scores = nearest_cluster_distance(model, x_scaled)
    preds = scores > threshold

    end = time.perf_counter()

    total_time = end - start
    time_per_window_ms = (total_time / n_test) * 1000

    print("\nDesktop inference timing:")
    print(f"windows tested: {n_test}")
    print(f"total time: {total_time:.6f} sec")
    print(f"time per window: {time_per_window_ms:.6f} ms")

    # save outputs
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT_CSV, index=False)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("Resource summary\n")
        f.write("================\n\n")

        f.write(f"features: {n_features}\n")
        f.write(f"clusters: {n_clusters}\n")
        f.write(f"threshold: {threshold:.6f}\n\n")

        f.write("Model storage estimate\n")
        f.write(report.to_string(index=False))
        f.write("\n\n")

        f.write("Main runtime buffers\n")
        f.write(f"raw 1-sec buffer int16: {raw_buffer_int16} bytes ({bytes_to_kb(raw_buffer_int16):.2f} KB)\n")
        f.write(f"raw 1-sec buffer float32: {raw_buffer_float32} bytes ({bytes_to_kb(raw_buffer_float32):.2f} KB)\n")
        f.write(f"feature vector float32: {feature_vector_float32} bytes\n")
        f.write(f"feature vector int16: {feature_vector_int16} bytes\n")
        f.write(f"feature vector int8: {feature_vector_int8} bytes\n")
        f.write(f"FFT temp complex64 estimate: {fft_temp_complex64} bytes ({bytes_to_kb(fft_temp_complex64):.2f} KB)\n\n")

        f.write("Rough K-means inference cost\n")
        f.write(f"distance ops estimate: {distance_ops}\n")
        f.write(f"nearest-center comparisons: {compare_ops}\n\n")

        f.write("Desktop inference timing\n")
        f.write(f"windows tested: {n_test}\n")
        f.write(f"total time: {total_time:.6f} sec\n")
        f.write(f"time per window: {time_per_window_ms:.6f} ms\n")

    print("\nSaved:")
    print(OUT_CSV)
    print(OUT_TXT)


if __name__ == "__main__":
    main()