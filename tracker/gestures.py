from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from enum import StrEnum


class Gesture(StrEnum):
    NONE = "Нет руки"
    DRAW = "Рисовать"
    ERASE = "Стереть"
    PALETTE = "Цвет"
    OPEN = "Открытая ладонь"
    CLEAR = "Очистить"


class GestureDetector:
    def __init__(self) -> None:
        self.positions: deque[tuple[float, float, float]] = deque(maxlen=8)
        self.last_clear = 0.0

    @staticmethod
    def distance(a: Sequence[float], b: Sequence[float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def classify(
        self, points: Sequence[Sequence[float]], now: float | None = None
    ) -> Gesture:
        instant = time.monotonic() if now is None else now
        wrist = points[0]
        tips = (4, 8, 12, 16, 20)
        joints = (2, 6, 10, 14, 18)
        palm = max(self.distance(points[5], points[17]), 0.04)
        extended = [
            self.distance(points[tip], wrist)
            > self.distance(points[joint], wrist) * 1.12
            for tip, joint in zip(tips[1:], joints[1:])
        ]
        self.positions.append((instant, wrist[0], wrist[1]))
        if sum(extended) == 0:
            return Gesture.ERASE
        if self.distance(points[4], points[8]) < palm * 0.34:
            return Gesture.PALETTE
        if extended[0] and not any(extended[1:]):
            return Gesture.DRAW
        if all(extended):
            if len(self.positions) >= 5:
                first = self.positions[0]
                last = self.positions[-1]
                elapsed = last[0] - first[0]
                if (
                    0.08 <= elapsed <= 0.7
                    and abs(last[1] - first[1]) > 0.16
                    and instant - self.last_clear > 1.2
                ):
                    self.last_clear = instant
                    return Gesture.CLEAR
            return Gesture.OPEN
        return Gesture.OPEN
