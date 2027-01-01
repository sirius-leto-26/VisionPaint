from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from vg.vbezier import VectorCubicBezier
from vg.vellipse import VectorEllipse
from vg.vgroup import VectorGroup
from vg.vline import VectorLine
from vg.vmask import VectorMask
from vg.vpolygon import VectorPolygon
from vg.vshape import VectorShape

Point = tuple[float, float]


def _sample_shape(shape):
    """Yield (points_norm, closed, thickness). Координаты 0..1."""
    if isinstance(shape, VectorGroup):
        paths = shape.paths or ()
        closed = shape.closed or ()
        thickness = shape.thickness or ()
        for i, path in enumerate(paths):
            if path:
                yield (
                    tuple((float(x), float(y)) for x, y in path),
                    bool(closed[i]) if i < len(closed) else False,
                    int(thickness[i]) if i < len(thickness) else 12,
                )
        for child in shape.children:
            yield from _sample_shape(child)
        return

    if isinstance(shape, VectorEllipse):
        n = max(48, int(getattr(shape, "segments", 30)) * 2)
        cx, cy = shape.center.x, shape.center.y
        rx, ry = shape.rx, shape.ry
        cr, sr = math.cos(shape.rotation), math.sin(shape.rotation)
        pts = []
        for i in range(n):
            t = 2 * math.pi * i / n
            x = rx * math.cos(t)
            y = ry * math.sin(t)
            pts.append((cx + x * cr - y * sr, cy + x * sr + y * cr))
        yield tuple(pts), True, 12
        return

    if isinstance(shape, VectorCubicBezier):
        arr = shape._compute_points()
        yield tuple((float(x), float(y)) for x, y in arr), False, 12
        return

    if isinstance(shape, VectorPolygon):
        yield tuple((p.x, p.y) for p in shape.points), True, 12
        return

    if isinstance(shape, VectorLine):
        yield tuple((p.x, p.y) for p in shape.points), False, 12
        return


class MaskTemplate:
    def __init__(
        self,
        identifier: str,
        name: str,
        difficulty: int,
        *,
        shapes: Sequence[VectorShape] = (),
        paths: Sequence[Sequence[Point]] = (),
        closed: Sequence[bool] = (),
        thickness: Sequence[int] = (),
        width: int = 512,
        height: int = 384,
        **legacy,
    ):
        self.identifier = identifier
        self.name = name
        self.difficulty = int(difficulty)
        self.shapes = tuple(shapes)
        self.width = int(width)
        self.height = int(height)
        self._paths = (
            tuple(tuple((float(x), float(y)) for x, y in p) for p in paths)
            if paths
            else None
        )
        self._closed = tuple(bool(c) for c in closed)
        self.thickness = tuple(int(t) for t in thickness)
        self.extra = legacy

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def _ensure_paths(self) -> None:
        if self._paths is not None:
            return
        if not self.shapes:
            self._paths = ()
            self._closed = ()
            return
        paths, closed, thickness = [], [], []
        for shape in self.shapes:
            for pts, is_closed, th in _sample_shape(shape):
                paths.append(pts)
                closed.append(is_closed)
                thickness.append(th)
        self._paths = tuple(paths)
        self._closed = tuple(closed)
        if not self.thickness:
            self.thickness = tuple(thickness)

    @property
    def paths(self):
        self._ensure_paths()
        return self._paths

    @property
    def closed(self):
        self._ensure_paths()
        return self._closed

    def iter_polylines(self):
        """Yield (points_norm, closed, thickness_px).
        Общий источник для превью и rasterize."""
        if self.shapes:
            for shape in self.shapes:
                yield from _sample_shape(shape)
            return
        self._ensure_paths()
        for i, path in enumerate(self._paths):
            th = self.thickness[i] if i < len(self.thickness) else 12
            cl = self._closed[i] if i < len(self._closed) else False
            yield path, cl, th

    def rasterize(
        self, width: int | None = None, height: int | None = None
    ) -> VectorMask:
        w = int(width or self.width)
        h = int(height or self.height)
        image = np.zeros((h, w), dtype=np.uint8)
        for pts, is_closed, th in self.iter_polylines():
            if not pts:
                continue
            coords = np.array(
                [[round(x * (w - 1)), round(y * (h - 1))] for x, y in pts],
                dtype=np.int32,
            )
            if len(coords) == 1:
                center = (int(coords[0, 0]), int(coords[0, 1]))
                cv2.circle(image, center, max(1, th // 2), (255,), -1, cv2.LINE_AA)
            else:
                cv2.polylines(
                    image, [coords], bool(is_closed), (255,), int(th), cv2.LINE_AA
                )
        return VectorMask(image > 0)

    @classmethod
    def from_legacy(
        cls, identifier, name, difficulty, paths, closed=(), thickness=(), **kw
    ):
        return cls(
            identifier,
            name,
            difficulty,
            paths=paths,
            closed=closed,
            thickness=thickness,
            **kw,
        )

    @classmethod
    def from_vector_file(cls, path, identifier=None, name=None, difficulty=1, **kw):
        from . import storage

        obj = storage.load(path)
        return cls(
            identifier or getattr(obj, "identifier", str(path)),
            name or str(path),
            difficulty,
            shapes=(obj,),
            **kw,
        )
