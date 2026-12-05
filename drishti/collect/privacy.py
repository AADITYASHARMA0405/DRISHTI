"""Hide faces before any image leaves the team: pixelate the head region of each person.

The head is located from COCO body keypoints (nose, eyes, ears, shoulders) when they are visible, otherwise
it falls back to the top part of the person box. Pixelation is used rather than Gaussian blur because it
cannot be undone by deblurring.
"""
from __future__ import annotations

import numpy as np

HEAD_KP = (0, 1, 2, 3, 4)          # COCO: nose, left/right eye, left/right ear
SHOULDERS = (5, 6)


def head_box(person_box, keypoints=None, kp_min_score: float = 2.0, pad: float = 0.35):
    """Return (x1, y1, x2, y2) covering the head. keypoints: (17, 3) array of x, y, score (or None)."""
    x1, y1, x2, y2 = person_box
    pw, ph = x2 - x1, y2 - y1
    if keypoints is not None:
        kp = np.asarray(keypoints, dtype=float)
        vis = [kp[i, :2] for i in HEAD_KP if kp[i, 2] >= kp_min_score]
        if vis:
            pts = np.stack(vis)
            cx, cy = pts.mean(0)
            side = max(np.ptp(pts[:, 0]) * (1 + 2 * pad), 0.15 * ph, 0.35 * pw)
            if all(kp[i, 2] >= kp_min_score for i in SHOULDERS):
                side = max(side, 0.6 * abs(kp[5, 0] - kp[6, 0]))
            return (cx - side / 2, cy - side * 0.6, cx + side / 2, cy + side * 0.4)
    # No reliable keypoints: top 22% of the box, central 70% of its width.
    return (x1 + 0.15 * pw, y1, x2 - 0.15 * pw, y1 + 0.22 * ph)


def blur_heads(image: np.ndarray, person_boxes, keypoints=None, block: int = 12) -> np.ndarray:
    """Return a copy of image (H, W, C uint8) with every person's head pixelated."""
    out = image.copy()
    h, w = out.shape[:2]
    for k, box in enumerate(person_boxes):
        hx1, hy1, hx2, hy2 = head_box(box, None if keypoints is None else keypoints[k])
        xa, ya = max(int(hx1), 0), max(int(hy1), 0)
        xb, yb = min(int(np.ceil(hx2)), w), min(int(np.ceil(hy2)), h)
        if xb <= xa or yb <= ya:
            continue
        region = out[ya:yb, xa:xb]
        bs = max(2, min(block, region.shape[0], region.shape[1]))
        for by in range(0, region.shape[0], bs):
            for bx in range(0, region.shape[1], bs):
                cell = region[by:by + bs, bx:bx + bs]
                cell[...] = cell.reshape(-1, cell.shape[-1]).mean(0).astype(out.dtype)
    return out
