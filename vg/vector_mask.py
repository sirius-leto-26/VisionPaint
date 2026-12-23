from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

Point = tuple[float, float]
Path = tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class VectorMask:
    pixels: np.ndarray

    def __post_init__(self) -> None:
        value = np.asarray(self.pixels, dtype=np.bool_)
        if value.ndim != 2 or not value.size:
            raise ValueError("Маска должна быть непустым двумерным массивом")
        value = np.ascontiguousarray(value)
        value.setflags(write=False)
        object.__setattr__(self, "pixels", value)

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @classmethod
    def empty(cls, width: int, height: int) -> VectorMask:
        if width < 1 or height < 1:
            raise ValueError("Размеры маски должны быть положительными")
        return cls(np.zeros((height, width), dtype=np.bool_))

    @classmethod
    def from_paths(
        cls,
        width: int,
        height: int,
        paths: Iterable[Sequence[Point]],
        thickness: int = 12,
        closed: bool = False,
    ) -> VectorMask:
        image = np.zeros((height, width), dtype=np.uint8)
        for path in paths:
            if not path:
                continue
            coords = np.array(
                [[round(x * (width - 1)), round(y * (height - 1))] for x, y in path],
                dtype=np.int32,
            )
            if len(coords) == 1:
                cv2.circle(image, tuple(coords[0]), max(1, thickness // 2), 255, -1)
            else:
                cv2.polylines(image, [coords], closed, 255, thickness, cv2.LINE_AA)
        return cls(image > 0)

    def resized(self, width: int, height: int) -> VectorMask:
        scaled = cv2.resize(self.pixels.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        return VectorMask(scaled > 0)

    def dilated(self, radius: int) -> VectorMask:
        if radius <= 0:
            return self
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        return VectorMask(cv2.dilate(self.pixels.astype(np.uint8), kernel) > 0)

    def normalized(self, width: int = 384, height: int = 384, padding: float = 0.1) -> VectorMask:
        ys, xs = np.where(self.pixels)
        if not len(xs):
            return VectorMask.empty(width, height)
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        cropped = self.pixels[top:bottom, left:right].astype(np.uint8)
        source_height, source_width = cropped.shape
        margin = max(2, round(min(width, height) * padding))
        available_width = max(1, width - margin * 2)
        available_height = max(1, height - margin * 2)
        scale = min(available_width / source_width, available_height / source_height)
        target_width = max(1, min(available_width, round(source_width * scale)))
        target_height = max(1, min(available_height, round(source_height * scale)))
        resized = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((height, width), dtype=np.uint8)
        offset_x = (width - target_width) // 2
        offset_y = (height - target_height) // 2
        canvas[offset_y:offset_y + target_height, offset_x:offset_x + target_width] = resized
        return VectorMask(canvas > 0)

    def iou(self, other: VectorMask) -> float:
        right = other.resized(self.width, self.height).pixels
        union = np.logical_or(self.pixels, right).sum()
        if union == 0:
            return 1.0
        return float(np.logical_and(self.pixels, right).sum() / union)

    def dice(self, other: VectorMask) -> float:
        right = other.resized(self.width, self.height).pixels
        total = int(self.pixels.sum()) + int(right.sum())
        if total == 0:
            return 1.0
        return float(2 * np.logical_and(self.pixels, right).sum() / total)

    def tolerant_scores(self, other: VectorMask, tolerance: int = 14) -> tuple[float, float]:
        right = other.resized(self.width, self.height)
        left_near = self.dilated(tolerance).pixels
        right_near = right.dilated(tolerance).pixels
        left_coverage = float(np.logical_and(self.pixels, right_near).sum() / max(1, self.pixels.sum()))
        right_coverage = float(np.logical_and(right.pixels, left_near).sum() / max(1, right.pixels.sum()))
        return (left_coverage + right_coverage) / 2, 2 * left_coverage * right_coverage / max(1e-9, left_coverage + right_coverage)

    def to_uint8(self) -> np.ndarray:
        return self.pixels.astype(np.uint8) * 255


@dataclass(frozen=True, slots=True)
class MaskTemplate:
    identifier: str
    name: str
    difficulty: int
    paths: tuple[Path, ...]
    closed: frozenset[int] = frozenset()

    def rasterize(self, width: int = 512, height: int = 384, thickness: int = 14) -> VectorMask:
        image = np.zeros((height, width), dtype=np.uint8)
        for index, path in enumerate(self.paths):
            coords = np.array(
                [[round(x * (width - 1)), round(y * (height - 1))] for x, y in path],
                dtype=np.int32,
            )
            if len(coords) == 1:
                cv2.circle(image, tuple(coords[0]), max(1, thickness // 2), 255, -1)
            else:
                cv2.polylines(image, [coords], index in self.closed, 255, thickness, cv2.LINE_AA)
        return VectorMask(image > 0)
