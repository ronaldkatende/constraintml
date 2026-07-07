from __future__ import annotations

from constraintml.baselines.tabular import BaselineResult


def metrics_latex_table(results: dict[str, BaselineResult], *, metrics: list[str] | None = None) -> str:
    """Create a simple paper-ready LaTeX table for baseline metrics."""
    if not results:
        return ""
    if metrics is None:
        all_metrics: list[str] = []
        for result in results.values():
            for key in result.metrics:
                if key not in all_metrics:
                    all_metrics.append(key)
        metrics = all_metrics
    cols = "l" + "r" * len(metrics)
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
    header = "Model & " + " & ".join(metrics) + r" \\" 
    lines.extend([header, "\\midrule"])
    for name, result in results.items():
        values = [f"{result.metrics[m]:.4f}" if m in result.metrics else "--" for m in metrics]
        row = name.replace("_", "\\_") + " & " + " & ".join(values) + r" \\" 
        lines.append(row)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)
