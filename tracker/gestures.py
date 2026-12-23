from __future__ import annotations

import math
from collections import Counter, deque
from enum import StrEnum
from typing import Sequence


class Gesture(StrEnum):
    NONE = "Нет жеста"
    DRAW = "Рисовать"
    MOVE = "Переместить курсор"
    ERASE = "Стереть"


class GestureDetector:
    def __init__(self) -> None:
        self.history: deque[Gesture] = deque(maxlen=3)
        self.last_gesture = Gesture.NONE

    @staticmethod
    def _angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
        first = tuple(a[index] - b[index] for index in range(3))
        second = tuple(c[index] - b[index] for index in range(3))
        first_length = math.sqrt(sum(value * value for value in first))
        second_length = math.sqrt(sum(value * value for value in second))
        if first_length < 1e-8 or second_length < 1e-8:
            return 0.0
        cosine = sum(first[index] * second[index] for index in range(3)) / (first_length * second_length)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    @classmethod
    def _is_extended(cls, points: Sequence[Sequence[float]], mcp: int, pip: int, tip: int, palm: float) -> bool:
        angle = cls._angle(points[mcp], points[pip], points[tip])
        reach = math.dist(points[mcp], points[tip])
        return angle >= 145.0 and reach >= palm * 0.42

    def classify(self, points: Sequence[Sequence[float]], now: float | None = None) -> Gesture:
        palm = max(math.dist(points[5], points[17]), 0.035)
        extended = (
            self._is_extended(points, 5, 6, 8, palm),
            self._is_extended(points, 9, 10, 12, palm),
            self._is_extended(points, 13, 14, 16, palm),
            self._is_extended(points, 17, 18, 20, palm),
        )
        if extended == (True, False, False, False):
            detected = Gesture.DRAW
        elif extended == (True, True, False, False):
            detected = Gesture.MOVE
        elif not any(extended):
            detected = Gesture.ERASE
        else:
            detected = Gesture.NONE
        self.history.append(detected)
        counts = Counter(self.history)
        candidate, count = counts.most_common(1)[0]
        if candidate == detected and count >= 2:
            self.last_gesture = detected
        elif len(self.history) == 1:
            self.last_gesture = detected
        return self.last_gesture

    def reset(self) -> None:
        self.history.clear()
        self.last_gesture = Gesture.NONE
