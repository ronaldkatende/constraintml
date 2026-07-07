from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from constraintml.audit.profile import ConstraintProfile
from constraintml.baselines.tabular import BaselineResult
from constraintml.noharm.decision import Decision
from constraintml.reports.constraint_card import constraint_card_markdown


@dataclass(frozen=True)
class ConstraintExperimentResult:
    """Container returned by ``ConstraintExperiment.run``."""

    profile: ConstraintProfile
    decision: Decision
    baseline_results: dict[str, BaselineResult]
    candidate_metrics: dict[str, float]
    repeat_metrics: list[dict[str, Any]] = field(default_factory=list)
    stress_summary: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "decision": self.decision.to_dict(),
            "baseline_results": {k: v.to_dict() for k, v in self.baseline_results.items()},
            "candidate_metrics": self.candidate_metrics,
            "repeat_metrics": self.repeat_metrics,
            "stress_summary": self.stress_summary,
            "metadata": self.metadata,
        }

    def to_markdown(self) -> str:
        lines = [constraint_card_markdown(self.profile, self.decision)]
        if self.candidate_metrics:
            lines.extend(["", "## Candidate metrics", "", "| metric | value |", "|---|---:|"])
            for key, value in self.candidate_metrics.items():
                lines.append(f"| {key} | {value:.6g} |")
        if self.repeat_metrics:
            lines.extend(["", "## Repeat-level metrics", ""])
            try:
                lines.append(pd.DataFrame(self.repeat_metrics).to_markdown(index=False))
            except Exception:
                lines.append("```text\n" + pd.DataFrame(self.repeat_metrics).to_string(index=False) + "\n```")
        if self.stress_summary:
            lines.extend(["", "## Stress summary", ""])
            try:
                lines.append(pd.DataFrame(self.stress_summary).to_markdown(index=False))
            except Exception:
                lines.append("```text\n" + pd.DataFrame(self.stress_summary).to_string(index=False) + "\n```")
        return "\n".join(lines)

    def write_outputs(self, output_dir: str | Path) -> dict[str, Path]:
        """Write standard report files to ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}

        card = out / "constraint_card.md"
        card.write_text(constraint_card_markdown(self.profile, self.decision), encoding="utf-8")
        paths["constraint_card"] = card

        decision_path = out / "no_harm_decision.md"
        decision_path.write_text(self.decision.to_markdown(), encoding="utf-8")
        paths["no_harm_decision"] = decision_path

        if self.repeat_metrics:
            repeat_path = out / "repeat_metrics.csv"
            pd.DataFrame(self.repeat_metrics).to_csv(repeat_path, index=False)
            paths["repeat_metrics"] = repeat_path

        if self.stress_summary:
            stress_path = out / "stress_summary.csv"
            pd.DataFrame(self.stress_summary).to_csv(stress_path, index=False)
            paths["stress_summary"] = stress_path

        return paths
