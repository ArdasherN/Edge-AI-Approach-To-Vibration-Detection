from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


# File paths
ZIP_PATH = Path("data/raw/fraunhofer_eas_dataset_for_unbalance_detection_v2.zip")
OUT_PATH = Path("data/processed/features_clean.csv")


# Data settings
SAMPLE_RATE = 4096

# 1 second windows
WINDOW_SIZE = SAMPLE_RATE

# No overlap for now
STEP_SIZE = SAMPLE_RATE

CHUNK_SIZE = 250_000

VIBRATION_COL = "Vibration_1"
RPM_COL = "Measured_RPM"


FILES_TO_PROCESS = [
    "0D.csv",
    "0E.csv",
    "1E.csv",
    "2E.csv",
    "3E.csv",
    "4E.csv",
]


# Keep RPM in a normal running range
MIN_RPM = 1000
MAX_RPM = 2000

# Skip windows where RPM changes too much
MAX_RPM_STD = 40


def compute_rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def compute_kurtosis(x: np.ndarray) -> float:
    std = np.std(x)

    if std < 1e-12:
        return 0.0

    z = (x - np.mean(x)) / std
    return float(np.mean(z ** 4))


def compute_spectral_entropy(power: np.ndarray) -> float:
    total_power = np.sum(power)

    if total_power <= 1e-12:
        return 0.0

    p = power / total_power
    p = p[p > 0]

    return float(-np.sum(p * np.log2(p)))


def compute_band_energy(
    freqs: np.ndarray,
    power: np.ndarray,
    low: float,
    high: float,
) -> float:
    mask = (freqs >= low) & (freqs < high)

    if not np.any(mask):
        return 0.0

    return float(np.sum(power[mask]))


def extract_features(vibration_window: np.ndarray, rpm_window: np.ndarray) -> dict:
    x = vibration_window.astype(np.float64)

    rpm_mean = float(np.mean(rpm_window))
    rpm_std = float(np.std(rpm_window))

    # Center the vibration signal
    x = x - np.mean(x)

    rms = compute_rms(x)
    std = float(np.std(x))
    max_abs = float(np.max(np.abs(x)))
    peak_to_peak = float(np.max(x) - np.min(x))
    crest_factor = float(max_abs / (rms + 1e-12))
    kurtosis = compute_kurtosis(x)

    hann_window = np.hanning(len(x))
    fft_values = np.fft.rfft(x * hann_window)
    magnitude = np.abs(fft_values)
    power = magnitude ** 2
    freqs = np.fft.rfftfreq(len(x), d=1 / SAMPLE_RATE)

    if len(power) > 1:
        dominant_index = int(np.argmax(power[1:]) + 1)
        dominant_freq = float(freqs[dominant_index])
    else:
        dominant_freq = 0.0

    spectral_centroid = float(
        np.sum(freqs * power) / (np.sum(power) + 1e-12)
    )

    spectral_entropy = compute_spectral_entropy(power)

    return {
        "rpm_mean": rpm_mean,
        "rpm_std": rpm_std,
        "rms": rms,
        "std": std,
        "max_abs": max_abs,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "kurtosis": kurtosis,
        "dominant_freq": dominant_freq,
        "spectral_centroid": spectral_centroid,
        "spectral_entropy": spectral_entropy,
        "band_0_50": compute_band_energy(freqs, power, 0, 50),
        "band_50_100": compute_band_energy(freqs, power, 50, 100),
        "band_100_200": compute_band_energy(freqs, power, 100, 200),
        "band_200_400": compute_band_energy(freqs, power, 200, 400),
        "band_400_800": compute_band_energy(freqs, power, 400, 800),
        "band_800_1600": compute_band_energy(freqs, power, 800, 1600),
        "band_1600_2048": compute_band_energy(freqs, power, 1600, 2048),
    }


def metadata_from_filename(filename: str) -> dict:
    stem = Path(filename).stem

    condition = int(stem[0])
    split_code = stem[1]

    label = 0 if condition == 0 else 1

    return {
        "file_id": stem,
        "condition": condition,
        "split": "development" if split_code == "D" else "evaluation",
        "label": label,
        "label_name": "normal" if label == 0 else "abnormal",
    }


def process_file(zip_file: ZipFile, filename: str) -> list[dict]:
    print(f"\nProcessing {filename}...")

    meta = metadata_from_filename(filename)

    rows = []

    leftover_vibration = np.array([], dtype=np.float64)
    leftover_rpm = np.array([], dtype=np.float64)

    window_count = 0
    kept_count = 0
    skipped_count = 0

    with zip_file.open(filename, "r") as f:
        reader = pd.read_csv(f, chunksize=CHUNK_SIZE)

        for chunk in reader:
            for col in [VIBRATION_COL, RPM_COL]:
                if col not in chunk.columns:
                    raise ValueError(
                        f"Column {col} not found in {filename}. "
                        f"Available columns: {chunk.columns.tolist()}"
                    )

            vibration_values = (
                pd.to_numeric(chunk[VIBRATION_COL], errors="coerce")
                .dropna()
                .to_numpy()
            )

            rpm_values = (
                pd.to_numeric(chunk[RPM_COL], errors="coerce")
                .dropna()
                .to_numpy()
            )

            n = min(len(vibration_values), len(rpm_values))
            vibration_values = vibration_values[:n]
            rpm_values = rpm_values[:n]

            if n == 0:
                continue

            vibration_signal = np.concatenate([leftover_vibration, vibration_values])
            rpm_signal = np.concatenate([leftover_rpm, rpm_values])

            start = 0

            while start + WINDOW_SIZE <= len(vibration_signal):
                vibration_window = vibration_signal[start:start + WINDOW_SIZE]
                rpm_window = rpm_signal[start:start + WINDOW_SIZE]

                window_count += 1

                rpm_mean = float(np.mean(rpm_window))
                rpm_std = float(np.std(rpm_window))

                is_active = MIN_RPM <= rpm_mean <= MAX_RPM
                is_stable = rpm_std <= MAX_RPM_STD

                if is_active and is_stable:
                    features = extract_features(vibration_window, rpm_window)

                    row = {
                        **meta,
                        "window_index": window_count,
                        **features,
                    }

                    rows.append(row)
                    kept_count += 1
                else:
                    skipped_count += 1

                start += STEP_SIZE

            leftover_vibration = vibration_signal[start:]
            leftover_rpm = rpm_signal[start:]

    print(f"  total windows: {window_count}")
    print(f"  kept windows: {kept_count}")
    print(f"  skipped windows: {skipped_count}")

    return rows


def main() -> None:
    print("Starting clean feature extraction...")

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Could not find dataset zip at: {ZIP_PATH}\n"
            "Run this from the project root folder."
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []

    with ZipFile(ZIP_PATH, "r") as z:
        for filename in FILES_TO_PROCESS:
            rows = process_file(z, filename)
            all_rows.extend(rows)

    features_df = pd.DataFrame(all_rows)
    features_df.to_csv(OUT_PATH, index=False)

    print("\nSaved clean features to:")
    print(OUT_PATH)

    print("\nFeature table shape:")
    print(features_df.shape)

    print("\nCounts by file:")
    print(features_df["file_id"].value_counts().sort_index())

    print("\nCounts by label:")
    print(features_df["label_name"].value_counts())

    print("\nRPM summary by file:")
    print(features_df.groupby("file_id")["rpm_mean"].describe())

    print("\nRMS summary by file:")
    print(features_df.groupby("file_id")["rms"].describe())


if __name__ == "__main__":
    main()