from __future__ import annotations

import numpy as np

from constraintml.noharm.decision import Decision


def plot_constraint_map(
    scarcity: np.ndarray,
    severity: np.ndarray,
    decision_codes: np.ndarray,
    *,
    ax=None,
):
    """Plot a simple constraint map.

    decision_codes can use 0=baseline, 1=accept candidate, 2=abstain.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    sc = ax.scatter(scarcity, severity, c=decision_codes)
    ax.set_xlabel("Data scarcity / inverse effective sample size")
    ax.set_ylabel("Shift / noise / missingness severity")
    ax.set_title("Constraint map")
    return ax, sc


def plot_no_harm_interval(decision: Decision, *, ax=None):
    """Plot main and stress delta confidence intervals against epsilon_safe."""
    import matplotlib.pyplot as plt

    intervals = {"main": decision.interval, **decision.stress_intervals}
    labels = list(intervals)
    means = np.array([intervals[k].delta_mean for k in labels], dtype=float)
    lowers = np.array([intervals[k].lower for k in labels], dtype=float)
    uppers = np.array([intervals[k].upper for k in labels], dtype=float)
    y = np.arange(len(labels))
    xerr = np.vstack([means - lowers, uppers - means])
    if ax is None:
        _, ax = plt.subplots()
    ax.errorbar(means, y, xerr=xerr, fmt="o", capsize=4)
    ax.axvline(decision.epsilon_safe, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("candidate minus baseline loss delta")
    ax.set_title("No-harm decision intervals")
    return ax


def plot_baseline_ranking(metric_values: dict[str, float], *, greater_is_better: bool = True, ax=None):
    """Plot baseline metric ranking."""
    import matplotlib.pyplot as plt

    ordered = sorted(metric_values.items(), key=lambda kv: kv[1], reverse=greater_is_better)
    names = [k for k, _ in ordered]
    values = [v for _, v in ordered]
    if ax is None:
        _, ax = plt.subplots()
    ax.barh(names, values)
    ax.invert_yaxis()
    ax.set_xlabel("metric value")
    ax.set_title("Baseline ranking")
    return ax


def plot_data_efficiency_curve(fractions: np.ndarray, candidate: np.ndarray, baseline: np.ndarray, *, ax=None):
    """Plot candidate and baseline performance across label fractions."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    ax.plot(fractions, candidate, marker="o", label="candidate")
    ax.plot(fractions, baseline, marker="o", label="baseline")
    ax.set_xlabel("label fraction")
    ax.set_ylabel("metric")
    ax.set_title("Data-efficiency curve")
    ax.legend()
    return ax


def plot_stress_heatmap(values: np.ndarray, row_labels: list[str], col_labels: list[str], *, ax=None):
    """Plot a simple stress-response heatmap."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    im = ax.imshow(values, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title("Stress-response heatmap")
    return ax, im
