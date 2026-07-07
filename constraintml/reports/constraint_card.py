from __future__ import annotations

from constraintml.audit.profile import ConstraintProfile
from constraintml.noharm.decision import Decision


def constraint_card_markdown(profile: ConstraintProfile, decision: Decision | None = None) -> str:
    """Create a Markdown constraint card."""
    severity = profile.severity()
    lines = [
        "# Constraint Card",
        "",
        "## Dataset profile",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| task | {profile.task} |",
        f"| n_samples | {profile.n_samples} |",
        f"| n_features | {profile.n_features} |",
        f"| p_over_n | {profile.p_over_n:.6g} |",
        f"| missing_rate | {profile.missing_rate:.6g} |",
        f"| constant_feature_rate | {profile.constant_feature_rate:.6g} |",
        f"| numeric_feature_rate | {profile.numeric_feature_rate:.6g} |",
    ]
    if profile.imbalance_ratio is not None:
        lines.append(f"| imbalance_ratio | {profile.imbalance_ratio:.6g} |")
    if profile.label_inconsistency_proxy is not None:
        lines.append(f"| label_inconsistency_proxy | {profile.label_inconsistency_proxy:.6g} |")
    if profile.shift_score is not None:
        lines.append(f"| shift_score | {profile.shift_score:.6g} |")
    if profile.memory_score is not None:
        lines.append(f"| memory_score | {profile.memory_score:.6g} |")
    if profile.effective_n is not None:
        lines.append(f"| effective_n | {profile.effective_n:.6g} |")

    lines.extend(["", "## Severity", "", "Severity bands are diagnostic heuristics, not universal thresholds.", "", "| constraint | severity |", "|---|---|"])
    for name, sev in severity.items():
        lines.append(f"| {name} | {sev} |")

    flags = profile.structure_flags.to_dict()
    lines.extend(["", "## Structure flags", "", "| flag | value |", "|---|---|"])
    for name, val in flags.items():
        lines.append(f"| {name} | {val} |")

    if profile.label_inconsistency_proxy is not None:
        lines.extend(["", "## Diagnostic notes", "", "- `label_inconsistency_proxy` is a screening signal, not proof of label noise."])

    if profile.warnings:
        lines.extend(["", "## Warnings", ""])
        for w in profile.warnings:
            lines.append(f"- {w}")

    if decision is not None:
        lines.extend(["", decision.to_markdown()])
    return "\n".join(lines)
