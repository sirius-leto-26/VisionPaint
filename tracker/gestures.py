from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum


class Gesture(StrEnum):
    NONE = "Нет жеста"
    DRAW = "Рисовать"
    MOVE = "Переместить курсор"
    ERASE = "Стереть"


class GestureDetector:
    def __init__(self) -> None:
        self.last_gesture = Gesture.NONE
        self.candidate_gesture = Gesture.NONE
        self.candidate_count = 0
        self.missing_count = 0

    @staticmethod
    def _angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
        first = tuple(a[index] - b[index] for index in range(3))
        second = tuple(c[index] - b[index] for index in range(3))
        first_length = math.sqrt(sum(value * value for value in first))
        second_length = math.sqrt(sum(value * value for value in second))
        if first_length < 1e-8 or second_length < 1e-8:
            return 0.0
        cosine = sum(first[index] * second[index] for index in range(3)) / (
            first_length * second_length
        )
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    @classmethod
    def _is_extended(
        cls,
        points: Sequence[Sequence[float]],
        mcp: int,
        pip: int,
        tip: int,
        palm: float,
    ) -> bool:
        angle = cls._angle(points[mcp], points[pip], points[tip])
        wrist_reach = math.dist(points[0], points[tip])
        pip_reach = math.dist(points[0], points[pip])
        segment_reach = math.dist(points[pip], points[tip])
        return (
            angle >= 148.0
            and wrist_reach >= pip_reach + palm * 0.16
            and segment_reach >= palm * 0.26
        )

    @classmethod
    def _classify_raw(cls, points: Sequence[Sequence[float]]) -> Gesture:
        palm = max(math.dist(points[5], points[17]), 0.035)
        palm_center = points[9]
        finger_chains = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
        extended = tuple(
            cls._is_extended(points, *chain, palm) for chain in finger_chains
        )
        tip_distances = tuple(
            math.dist(points[tip], palm_center) for tip in (8, 12, 16, 20)
        )
        curled = tuple(
            cls._angle(points[mcp], points[pip], points[tip]) < 158.0
            and distance < palm * 1.28
            for (mcp, pip, tip), distance in zip(finger_chains, tip_distances)
        )
        if all(extended[:2]):
            return Gesture.MOVE
        if extended[0] and not extended[1] and not extended[2]:
            return Gesture.DRAW
        if all(curled) and sum(tip_distances) / 4 < palm * 1.12:
            return Gesture.ERASE
        return Gesture.NONE

    def classify(
        self, points: Sequence[Sequence[float]], now: float | None = None
    ) -> Gesture:
        raw = self._classify_raw(points)
        if raw == Gesture.NONE:
            self.candidate_gesture = Gesture.NONE
            self.candidate_count = 0
            self.missing_count += 1
            if self.missing_count <= 2 and self.last_gesture in (
                Gesture.DRAW,
                Gesture.MOVE,
                Gesture.ERASE,
            ):
                return self.last_gesture
            self.last_gesture = Gesture.NONE
            return Gesture.NONE
        self.missing_count = 0
        if raw == self.candidate_gesture:
            self.candidate_count += 1
        else:
            self.candidate_gesture = raw
            self.candidate_count = 1
        required = 3 if raw == Gesture.ERASE else 2
        if self.candidate_count >= required:
            self.last_gesture = raw
        return self.last_gesture

    def reset(self) -> None:
        self.last_gesture = Gesture.NONE
        self.candidate_gesture = Gesture.NONE
        self.candidate_count = 0
        self.missing_count = 0
