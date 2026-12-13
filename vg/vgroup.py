import math
from dataclasses import dataclass, field

import numpy as np

from .vbezier import VectorCubicBezier
from .vellipse import VectorEllipse
from .vline import VectorLine
from .vpolygon import VectorPolygon
from .vshape import VectorShape


@dataclass
class VectorGroup(VectorShape):
    children: list[VectorShape] = field(default_factory=list)

    def _compute_points(self) -> np.ndarray:
        raise NotImplementedError("VectorGroup does not implement _compute_points. ")

    def draw(self, canvas, group_styles=None):
        """Rendering in CTkCanvas.

        Recursively traverses the children. The style is taken from `child.style`;
        `group_styles` (optional) overrides the style based on the child's index.
        """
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
        """Draw a single leaf object with a specified style.

        Supported style keys:
          - outline: outline color
          - fill:    fill color (for polygon/ellipse); ignored for line/bezier
          - width:   thickness of the outline
        """
        stroke = style.get("outline", "#000000")
        fill = style.get("fill", "#000000")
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
                    fill=fill,
                    width=width,
                )

        elif type(child) is VectorEllipse:
            N = 64
            angle = math.radians(float(child.rotation))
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
                fill=fill,
                width=width,
            )
