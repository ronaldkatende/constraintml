from __future__ import annotations

DEFAULT_STRESS_GRID = {
    "label_fraction": [0.2, 0.5, 1.0],
    "missing_rate": [0.0, 0.1],
    "feature_noise": [0.0, 0.1],
    "label_noise": [0.0, 0.05],
}

DEFAULT_STRESS_TESTS = ["scarcity", "missingness", "feature_noise"]
