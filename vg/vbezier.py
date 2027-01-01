from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vg.vpoint import VectorPoint
from vg.vshape import VectorShape


@dataclass
class VectorCubicBezier(VectorShape):
    p0: VectorPoint = field(default_factory=lambda: VectorPoint(0, 0))
    p1: VectorPoint = field(default_factory=lambda: VectorPoint(0, 0))
    p2: VectorPoint = field(default_factory=lambda: VectorPoint(0, 0))
    p3: VectorPoint = field(default_factory=lambda: VectorPoint(0, 0))
    segments: int = 30

    def _compute_points(self) -> np.ndarray:
        t = np.linspace(0, 1, self.segments)[:, None]
        pts = np.array(
            [
                [self.p0.x, self.p0.y],
                [self.p1.x, self.p1.y],
                [self.p2.x, self.p2.y],
                [self.p3.x, self.p3.y],
            ],
            dtype=np.float64,
        )
        # Vector formula of Bezier's cubic line
        return (
            (1 - t) ** 3 * pts[0]
            + 3 * (1 - t) ** 2 * t * pts[1]
            + 3 * (1 - t) * t**2 * pts[2]
            + t**3 * pts[3]
        )
