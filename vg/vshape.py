from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass
class VectorShape(ABC):
    stroke_color: str = "#FFFFFF"
    stroke_width: float = 1.0
    fill_color: str | None = None

    @abstractmethod
    def _compute_points(self) -> np.ndarray:
        """Internal coords computing metod"""
        pass

    @cached_property
    def render_coords(self) -> tuple[float, ...]:
        """Ready-for-CTk coords tuple"""
        pts = self._compute_points()
        return tuple(pts.ravel().tolist())