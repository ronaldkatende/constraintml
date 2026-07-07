from __future__ import annotations

from dataclasses import asdict, dataclass, field

from constraintml._typing import DecisionLabel
from constraintml.noharm.uncertainty import BootstrapInterval


@dataclass(frozen=True)
class Decision:
    label: DecisionLabel
    metric: str
    baseline_name: str
    epsilon_safe: float
    interval: BootstrapInterval
    stress_intervals: dict[str, BootstrapInterval] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["interval"] = asdict(self.interval)
        data["stress_intervals"] = {k: asdict(v) for k, v in self.stress_intervals.items()}
        return data

    def to_markdown(self) -> str:
        lines = [
            "# ConstraintML no-harm decision",
            "",
            f"**Decision:** `{self.label}`",
            f"**Metric:** `{self.metric}`",
            f"**Baseline:** `{self.baseline_name}`",
            f"**epsilon_safe:** `{self.epsilon_safe:.6g}`",
            "",
            "## Main paired-bootstrap interval",
            "",
            "| delta_mean | lower | upper | alpha |",
            "|---:|---:|---:|---:|",
            f"| {self.interval.delta_mean:.6g} | {self.interval.lower:.6g} | {self.interval.upper:.6g} | {self.interval.alpha:.3g} |",
        ]
        if self.stress_intervals:
            lines.extend(["", "## Stress regimes", "", "| regime | delta_mean | lower | upper |", "|---|---:|---:|---:|"])
            for name, interval in self.stress_intervals.items():
                lines.append(
                    f"| {name} | {interval.delta_mean:.6g} | {interval.lower:.6g} | {interval.upper:.6g} |"
                )
        if self.rationale:
            lines.extend(["", "## Rationale", "", self.rationale])
        return "\n".join(lines)
