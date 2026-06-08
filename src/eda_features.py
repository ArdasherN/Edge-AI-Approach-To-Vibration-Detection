from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


FEATURES_PATH = Path("data/processed/features_clean.csv")
FIG_DIR = Path("outputs/figures")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_PATH)

    print("Loaded features:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nCounts by file:")
    print(df["file_id"].value_counts().sort_index())

    print("\nCounts by label:")
    print(df["label_name"].value_counts())

    print("\nBasic RMS summary by file:")
    print(df.groupby("file_id")["rms"].describe())

    # Plot 1: RMS over windows
    plt.figure(figsize=(10, 5))
    for file_id, group in df.groupby("file_id"):
        plt.plot(group["window_index"], group["rms"], label=file_id, alpha=0.8)

    plt.title("RMS vibration over windows")
    plt.xlabel("Window index")
    plt.ylabel("RMS vibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rms_over_windows.png", dpi=200)
    plt.close()

    # Plot 2: Dominant frequency over windows
    plt.figure(figsize=(10, 5))
    for file_id, group in df.groupby("file_id"):
        plt.plot(group["window_index"], group["dominant_freq"], label=file_id, alpha=0.8)

    plt.title("Dominant frequency over windows")
    plt.xlabel("Window index")
    plt.ylabel("Dominant frequency (Hz)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "dominant_frequency_over_windows.png", dpi=200)
    plt.close()

    # Plot 3: RMS boxplot by file
    plt.figure(figsize=(8, 5))
    df.boxplot(column="rms", by="file_id")
    plt.title("RMS distribution by file")
    plt.suptitle("")
    plt.xlabel("File ID")
    plt.ylabel("RMS vibration")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rms_boxplot_by_file.png", dpi=200)
    plt.close()

    # Plot 4: Feature scatter
    plt.figure(figsize=(7, 5))
    for label_name, group in df.groupby("label_name"):
        plt.scatter(
            group["rms"],
            group["spectral_centroid"],
            label=label_name,
            alpha=0.5,
            s=12,
        )

    plt.title("RMS vs spectral centroid")
    plt.xlabel("RMS vibration")
    plt.ylabel("Spectral centroid")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rms_vs_spectral_centroid.png", dpi=200)
    plt.close()

    print("\nSaved figures to:")
    print(FIG_DIR)


if __name__ == "__main__":
    main()