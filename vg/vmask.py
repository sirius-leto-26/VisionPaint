from __future__ import annotations

import cv2
import numpy as np


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _match_shape(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Приводит маску a к форме b, если они разные."""
    if a.shape == b.shape:
        return a
    return cv2.resize(
        a.astype(np.uint8),
        (b.shape[1], b.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


class VectorMask:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=bool)

    @property
    def mask(self) -> np.ndarray:
        return self.data

    @property
    def shape(self):
        return self.data.shape

    def iou(self, other: "VectorMask") -> float:
        b = other.data
        a = _match_shape(self.data, b)
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        return float(inter / union) if union else 0.0

    def dice(self, other: "VectorMask") -> float:
        b = other.data
        a = _match_shape(self.data, b)
        inter = int(np.logical_and(a, b).sum())
        denom = int(a.sum()) + int(b.sum())
        return float(2 * inter / denom) if denom else 0.0

    def tolerant_scores(self, other: "VectorMask", tolerance: int = 14):
        b = other.data
        a = _match_shape(self.data, b)
        sa, sb = int(a.sum()), int(b.sum())
        if sa == 0 and sb == 0:
            return 1.0, 1.0
        if sa == 0 or sb == 0:
            return 0.0, 0.0
        da = _dilate(a, tolerance)
        db = _dilate(b, tolerance)
        precision = float(np.logical_and(a, db).sum() / sa)
        recall = float(np.logical_and(b, da).sum() / sb)
        denom = precision + recall
        tol_dice = 2 * precision * recall / denom if denom else 0.0
        fuzzy_union = precision + recall - precision * recall
        tol_iou = (precision * recall) / fuzzy_union if fuzzy_union else 0.0
        return tol_iou, tol_dice
