from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StructureFlags:
    has_time: bool = False
    has_groups: bool = False
    has_spatial: bool = False
    has_graph: bool = False
    has_physics: bool = False
    has_pde_grid: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


def infer_structure_flags(
    *,
    timestamps: Any | None = None,
    groups: Any | None = None,
    coordinates: Any | None = None,
    graph: Any | None = None,
    physics_metadata: dict[str, Any] | None = None,
) -> StructureFlags:
    physics_metadata = physics_metadata or {}
    return StructureFlags(
        has_time=timestamps is not None,
        has_groups=groups is not None,
        has_spatial=coordinates is not None,
        has_graph=graph is not None,
        has_physics=bool(physics_metadata),
        has_pde_grid=bool(physics_metadata.get("pde_grid", False)),
    )
