from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


FEATURES_PATH = Path("data/processed/features_clean.csv")
MODEL_PATH = Path("outputs/models/final_kmeans_model.pkl")

OUT_PATH = Path("outputs/quantized_kmeans_results.csv")


def nearest_dist_float(x, centers):
    # normal float distance
    dists = np.sqrt(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    return dists.min(axis=1)


def quantize_symmetric(x, bits, scale):
    # simple signed symmetric quantization
    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))

    q = np.round(x / scale)
    q = np.clip(q, qmin, qmax)

    return q.astype(np.int32)


def nearest_dist_quantized(x, centers, bits, scale):
    # quantized values, then convert distance back to float-ish units
    x_q = quantize_symmetric(x, bits, scale)
    centers_q = quantize_symmetric(centers, bits, scale)

    diffs = x_q[:, None, :] - centers_q[None, :, :]
    dists_q = np.sqrt((diffs ** 2).sum(axis=2))

    return dists_q.min(axis=1) * scale


def get_scale(train_scaled, centers, bits):
    # scale picked from train/centers only, not test
    qmax = (2 ** (bits - 1)) - 1

    max_abs = max(
        np.max(np.abs(train_scaled)),
        np.max(np.abs(centers)),
    )

    return max_abs / qmax


def eval_predictions(test_df, scores, threshold):
    y_true = test_df["label"].to_numpy()
    y_pred = (scores > threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    acc = accuracy_score(y_true, y_pred)

    temp = test_df.copy()
    temp["prediction"] = y_pred

    by_file = (
        temp
        .groupby("file_id")["prediction"]
        .mean()
        .to_dict()
    )

    return {
        "accuracy": acc,
        "abnormal_precision": precision,
        "abnormal_recall": recall,
        "abnormal_f1": f1,
        "false_alarm_0E": by_file.get("0E", np.nan),
        "detect_1E": by_file.get("1E", np.nan),
        "detect_2E": by_file.get("2E", np.nan),
        "detect_3E": by_file.get("3E", np.nan),
        "detect_4E": by_file.get("4E", np.nan),
    }


def main():
    df = pd.read_csv(FEATURES_PATH)

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_cols = bundle["feature_cols"]

    centers = model.cluster_centers_

    train_df = df[df["file_id"] == "0D"].copy()
    test_df = df[df["file_id"].isin(["0E", "1E", "2E", "3E", "4E"])].copy()

    x_train = train_df[feature_cols].to_numpy()
    x_test = test_df[feature_cols].to_numpy()

    x_train_scaled = scaler.transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    rows = []

    # float32 baseline
    float_scores = nearest_dist_float(x_test_scaled, centers)
    float_result = eval_predictions(test_df, float_scores, threshold)
    float_result.update({
        "mode": "float32",
        "bits": 32,
        "scale": np.nan,
    })
    rows.append(float_result)

    # int16 and int8 simulated versions
    for bits in [16, 8]:
        scale = get_scale(x_train_scaled, centers, bits)

        q_scores = nearest_dist_quantized(
            x=x_test_scaled,
            centers=centers,
            bits=bits,
            scale=scale,
        )

        result = eval_predictions(test_df, q_scores, threshold)
        result.update({
            "mode": f"int{bits}_sim",
            "bits": bits,
            "scale": scale,
        })

        rows.append(result)

    results = pd.DataFrame(rows)

    # storage estimate for final model
    n_features = len(feature_cols)
    n_clusters = centers.shape[0]
    n_values = (n_clusters * n_features) + (2 * n_features) + 1

    results["model_values"] = n_values
    results["model_storage_bytes"] = results["bits"].apply(
        lambda b: n_values * 4 if b == 32 else n_values * (b // 8)
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_PATH, index=False)

    print("Quantized K-means results:")
    print(results.to_string(index=False))

    print(f"\nSaved results to: {OUT_PATH}")


if __name__ == "__main__":
    main()