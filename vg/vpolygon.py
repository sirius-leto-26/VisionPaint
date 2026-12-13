from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vline import VectorLine


@dataclass
class VectorPolygon(VectorLine):
    def _compute_points(self) -> np.ndarray:
        pts = super()._compute_points()
        if len(pts) > 2 and not np.array_equal(pts[0], pts[-1]):
            return np.vstack([pts, pts[0]])
        return pts
