"""OCR quadrilateral suppression, ranked by detector confidence."""

from collections.abc import Sequence

import cv2
import numpy as np


def keep_ocr_box_indices(
    boxes: Sequence[np.ndarray], scores: Sequence[float], threshold: float = 0.30
) -> list[int]:
    if not 0 < threshold <= 1 or len(boxes) != len(scores):
        raise ValueError("invalid OCR NMS inputs")
    hulls = [cv2.convexHull(np.asarray(box, np.float32)) for box in boxes]
    areas = [cv2.contourArea(hull) for hull in hulls]
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda idx: -scores[idx]):
        if areas[i] <= 0:
            continue
        for j in kept:
            intersection, _ = cv2.intersectConvexConvex(hulls[i], hulls[j])
            union = areas[i] + areas[j] - intersection
            if union > 0 and intersection / union >= threshold:
                break
        else:
            kept.append(i)
    return kept
