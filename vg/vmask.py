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
        a, b = self.data, other.data
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        return float(inter / union) if union else 0.0

    def dice(self, other: "VectorMask") -> float:
        a, b = self.data, other.data
        inter = int(np.logical_and(a, b).sum())
        denom = int(a.sum()) + int(b.sum())
        return float(2 * inter / denom) if denom else 0.0

    def tolerant_scores(self, other: "VectorMask", tolerance: int = 14):
        a, b = self.data, other.data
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