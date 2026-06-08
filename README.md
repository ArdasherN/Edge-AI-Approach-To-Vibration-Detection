# TinyML Vibration Anomaly Detection for Rotating Machinery

This project builds a compact edge-oriented vibration anomaly detection pipeline for rotating machinery. It uses the Fraunhofer rotating shaft unbalance dataset and simulates a streaming sensor pipeline with activity gating, spectral feature extraction, K-means anomaly scoring, temporal smoothing, and simulated int8 quantization.

## Main idea

The final model uses:
- 1-second vibration windows
- 7 spectral features
- K-means trained only on normal data
- 32 clusters
- 95th percentile anomaly threshold
- 2-of-last-3 smoothing rule
- simulated int8 deployment estimate

## Key result

The final spectral K-means model detects medium and strong unbalance much better than a simple RMS threshold baseline. Simulated int8 quantization reduces model storage from 956 bytes to 239 bytes with almost no F1 loss.

## Project structure

```text
src/                          Python scripts
outputs/                      Results, figures, model outputs
outputs/figures/              Final plots
outputs/models/               Final trained K-means model
requirements.txt              Python dependencies