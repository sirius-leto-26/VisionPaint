from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vg.vpoint import VectorPoint
from vg.vshape import VectorShape


@dataclass
class VectorLine(VectorShape):
    points: list[VectorPoint] = field(default_factory=list)

    def _compute_points(self) -> np.ndarray:
        return np.array([(p.x, p.y) for p in self.points], dtype=np.float64)
