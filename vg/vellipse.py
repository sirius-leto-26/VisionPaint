from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from vg.vbezier import VectorCubicBezier
from vg.vpoint import VectorPoint
from vg.vshape import VectorShape


@dataclass
class VectorEllipse(VectorShape):
    """
    An ellipse constructed from 4 cubic Bézier curves.
    center — center, rx/ry — semi-axes, rotation — rotation in radians.
    """

    center: VectorPoint = field(default_factory=lambda: VectorPoint(0.0, 0.0))
    rx: float = 1.0
    ry: float = 1.0
    rotation: float = 0.0
    segments: int = 30

    _beziers: tuple[VectorCubicBezier, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_beziers", self._build_beziers())

    def _build_beziers(self) -> tuple[VectorCubicBezier, ...]:
        k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0

        base = (
            (
                VectorPoint(1.0, 0.0),
                VectorPoint(1.0, k),
                VectorPoint(k, 1.0),
                VectorPoint(0.0, 1.0),
            ),  # 0° -> 90°
            (
                VectorPoint(0.0, 1.0),
                VectorPoint(-k, 1.0),
                VectorPoint(-1.0, k),
                VectorPoint(-1.0, 0.0),
            ),  # 90° -> 180°
            (
                VectorPoint(-1.0, 0.0),
                VectorPoint(-1.0, -k),
                VectorPoint(-k, -1.0),
                VectorPoint(0.0, -1.0),
            ),  # 180° -> 270°
            (
                VectorPoint(0.0, -1.0),
                VectorPoint(k, -1.0),
                VectorPoint(1.0, -k),
                VectorPoint(1.0, 0.0),
            ),  # 270° -> 360°
        )

        cos_r = math.cos(self.rotation)
        sin_r = math.sin(self.rotation)
        cx, cy = self.center.x, self.center.y

        def transform(p: VectorPoint) -> VectorPoint:
            sx = p.x * self.rx
            sy = p.y * self.ry
            rot_x = sx * cos_r - sy * sin_r
            rot_y = sx * sin_r + sy * cos_r
            return VectorPoint(cx + rot_x, cy + rot_y)

        beziers = [
            VectorCubicBezier(
                p0=transform(p0n),
                p1=transform(p1n),
                p2=transform(p2n),
                p3=transform(p3n),
                segments=self.segments,
            )
            for p0n, p1n, p2n, p3n in base
        ]
        return tuple(beziers)

    def _compute_points(self) -> np.ndarray:
        parts = [b._compute_points()[:-1] for b in self._beziers[:-1]]
        parts.append(self._beziers[-1]._compute_points())
        return np.vstack(parts)

    @property
    def beziers(self) -> list[VectorCubicBezier]:
        return list(self._beziers)

    def to_cubic_beziers(self) -> list[VectorCubicBezier]:
        return self.beziers
