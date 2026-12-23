from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .vbezier import VectorCubicBezier
from .vellipse import VectorEllipse
from .vline import VectorLine
from .vpolygon import VectorPolygon
from .vshape import VectorShape

Point = tuple[float, float]
Path = Sequence[Point]


@dataclass
class VectorGroup(VectorShape):
    children: list = field(default_factory=list)

    paths: tuple[Path, ...] = field(default_factory=tuple)
    closed: tuple[bool, ...] = field(default_factory=tuple)
    thickness: tuple[int, ...] = field(default_factory=tuple)

    stroke_color: tuple[int, int, int] = (0, 0, 0)
    fill_color: tuple[int, int, int] | None = None
    line_aa: bool = True

    def _compute_points(self) -> np.ndarray:
        raise NotImplementedError(
            "VectorGroup is a container; render children directly"
        )

    def add_path(
        self, path: Sequence[Point], *, closed: bool = False, thickness: int = 12
    ) -> None:
        self.paths = tuple(self.paths) + (tuple((float(x), float(y)) for x, y in path),)
        self.closed = tuple(self.closed) + (bool(closed),)
        self.thickness = tuple(self.thickness) + (int(thickness),)

    def rasterize(self, width: int, height: int) -> np.ndarray:
        image = np.zeros((height, width), dtype=np.uint8)
        for path, is_closed, th in zip(self.paths, self.closed, self.thickness):
            if not path:
                continue
            coords = np.array(
                [[round(x * (width - 1)), round(y * (height - 1))] for x, y in path],
                dtype=np.int32,
            )
            if len(coords) == 1:
                cv2.circle(image, tuple(coords[0]), max(1, th // 2), 255, -1)
            else:
                cv2.polylines(
                    image,
                    [coords],
                    bool(is_closed),
                    255,
                    int(th),
                    cv2.LINE_AA if self.line_aa else 8,
                )
        return image

    def draw(self, canvas, group_styles=None):
        for i, child in enumerate(self.children):
            if isinstance(child, VectorGroup):
                child.draw(canvas)
                continue
            override = (
                group_styles[i]
                if group_styles is not None and i < len(group_styles)
                else None
            )
            st = override or getattr(child, "style", None) or {}
            self._draw_child(canvas, child, st)

    @staticmethod
    def _draw_child(canvas, child, style):
        stroke = style.get("outline", "#000000")
        fill = style.get("fill", None)
        width = style.get("width", 4)

        if type(child) is VectorLine:
            pts = [(float(p.x), float(p.y)) for p in child.points]
            if len(pts) >= 2:
                flat = [v for p in pts for v in p]
                canvas.create_line(*flat, fill=stroke, width=width)

        elif type(child) is VectorCubicBezier:
            p0, p1, p2, p3 = child.p0, child.p1, child.p2, child.p3
            N = 64
            flat = []
            for i in range(N + 1):
                t = i / N
                mt = 1.0 - t
                a = mt * mt * mt
                b = 3.0 * mt * mt * t
                c = 3.0 * mt * t * t
                d = t * t * t
                flat.append(a * p0.x + b * p1.x + c * p2.x + d * p3.x)
                flat.append(a * p0.y + b * p1.y + c * p2.y + d * p3.y)
            canvas.create_line(*flat, fill=stroke, width=width)

        elif type(child) is VectorPolygon:
            pts = [(float(p.x), float(p.y)) for p in child.points]
            if len(pts) >= 3:
                flat = [v for p in pts for v in p]
                canvas.create_polygon(
                    *flat,
                    outline=stroke if stroke else "",
                    fill=fill if fill else "",
                    width=width,
                )

        elif type(child) is VectorEllipse:
            N = 64
            angle = float(child.rotation)  # радианы, как в vellipse.py
            cos_r, sin_r = math.cos(angle), math.sin(angle)
            cx, cy = float(child.center.x), float(child.center.y)
            rx, ry = float(child.rx), float(child.ry)
            flat = []
            for i in range(N):
                t = 2.0 * math.pi * i / N
                x = rx * math.cos(t)
                y = ry * math.sin(t)
                flat.append(x * cos_r - y * sin_r + cx)
                flat.append(x * sin_r + y * cos_r + cy)
            canvas.create_polygon(
                *flat,
                outline=stroke if stroke else "",
                fill=fill if fill else "",
                width=width,
            )
