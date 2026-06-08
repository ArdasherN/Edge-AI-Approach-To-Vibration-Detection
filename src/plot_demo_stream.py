from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEMO_PATH = Path("outputs/demo_stream_results.csv")
FIG_DIR = Path("outputs/figures")
OUT_PATH = FIG_DIR / "demo_stream_anomaly_score.png"


STAGE_LABELS = {
    "inactive": "Inactive",
    "normal_active": "Normal active",
    "weak_unbalance": "Weak unbalance",
    "medium_unbalance": "Medium unbalance",
    "strong_unbalance": "Strong unbalance",
    "normal_recovery": "Normal recovery",
}


def add_stage_backgrounds(ax, df):
    """
    Adds background sections for each stage.
    """
    stages = df["demo_stage"].tolist()
    times = df["demo_time_s"].tolist()

    start_idx = 0

    for i in range(1, len(df) + 1):
        stage_changed = i == len(df) or stages[i] != stages[start_idx]

        if stage_changed:
            stage = stages[start_idx]
            start_time = times[start_idx]
            end_time = times[i - 1] + 1

            ax.axvspan(start_time, end_time, alpha=0.08)

            mid = (start_time + end_time) / 2
            ax.text(
                mid,
                0.98,
                STAGE_LABELS.get(stage, stage),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
            )

            start_idx = i


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DEMO_PATH)

    df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce")
    df["threshold"] = pd.to_numeric(df["threshold"], errors="coerce")

    active_df = df[df["activity_state"] == "active"].copy()
    inactive_df = df[df["activity_state"] == "inactive"].copy()

    threshold = df["threshold"].dropna().iloc[0]

    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    add_stage_backgrounds(ax, df)

    # Main score line
    ax.plot(
        active_df["demo_time_s"],
        active_df["anomaly_score"],
        marker="o",
        markersize=4,
        linewidth=1,
        label="Anomaly score",
    )

    # Inactive windows skip the model
    if len(inactive_df) > 0:
        ax.scatter(
            inactive_df["demo_time_s"],
            np.full(len(inactive_df), 0.2),
            marker="x",
            s=50,
            label="Inactive windows",
        )

    # Model threshold
    ax.axhline(
        threshold,
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold = {threshold:.3f}",
    )

    # Raw abnormal points
    raw_not_normal = df[df["raw_output"] == "NOT_NORMAL"].copy()
    ax.scatter(
        raw_not_normal["demo_time_s"],
        raw_not_normal["anomaly_score"],
        marker="x",
        s=70,
        label="Raw NOT_NORMAL",
    )

    # Smoothed abnormal points
    smoothed_not_normal = df[df["smoothed_output"] == "NOT_NORMAL"].copy()
    ax.scatter(
        smoothed_not_normal["demo_time_s"],
        smoothed_not_normal["anomaly_score"],
        marker="o",
        s=90,
        facecolors="none",
        linewidths=1.5,
        label="Smoothed NOT_NORMAL",
    )

    ax.set_title("Simulated streaming vibration anomaly detection demo")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Anomaly score")

    # Helps show both small and large scores
    ax.set_yscale("log")
    ax.set_ylim(
        0.1,
        max(active_df["anomaly_score"].max() * 1.5, threshold * 2),
    )

    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=200)
    plt.close()

    print(f"Saved plot to: {OUT_PATH}")


if __name__ == "__main__":
    main()