"""Correct a predicted camera mapping on the painted lines of the pitch.

Chained optical flow drifts: every frame adds a small error, and on compressed
broadcast footage those errors point the same way. The painted lines do not
move, so aligning the predicted markings with them removes the drift.
"""

import cv2
import numpy as np

from ..sports import Pitch, markings
from .homography import project

MIN_CONTRAST = 14.0  # grey levels between a line and the grass on both sides
MIN_MATCHES = 40
MIN_MATCHED_SHARE = 0.3
MAX_MEDIAN_PX = 2.0
MAX_LINE_M = 0.35  # painted lines look up to twice their width once blurred
PRIOR_WEIGHT = 0.03  # pull of the prediction, for what no visible line constrains
# Real lenses bend lines by a few pixels. A tighter cut would let the longest
# line win and discard the others, which alone fix the scale along the pitch.
MIN_CUT_PX = 5.0


def line_samples(pitch: Pitch, step: float = 0.5):
    """Points every `step` metres on the painted lines, with unit tangents."""
    points, tangents = [], []
    painted = markings(pitch)
    for polyline in painted.solid + painted.dashed:
        for a, b in zip(np.asarray(polyline, float), np.asarray(polyline, float)[1:]):
            length = np.linalg.norm(b - a)
            if length < 1e-9:
                continue
            n = max(1, int(round(length / step)))
            t = (np.arange(n) + 0.5) / n
            points.append(a + t[:, None] * (b - a))
            tangents.append(np.tile((b - a) / length, (n, 1)))
    return np.concatenate(points), np.concatenate(tangents)


def _whiteness(image, boxes):
    # Paint is bright in every channel; grass and most adverts are not.
    white = image.min(axis=2)
    if boxes is not None:
        white = white.copy()
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            cv2.rectangle(
                white, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), 0, -1
            )
    return white


def _measure(white, pixels, normals, radius, widest):
    """Signed distance along each normal to a thin bright ridge, NaN if none.

    `widest` is the largest believable line width at each sample, in pixels.
    """
    margin = int(np.ceil(widest.max()))
    offsets = np.arange(-radius - margin, radius + margin + 1, dtype=np.float32)
    grid = pixels[:, None, :] + offsets[None, :, None] * normals[:, None, :]
    # remap cannot address more than 32767 rows, hence the chunks.
    profile = np.concatenate(
        [
            cv2.remap(
                white,
                part[..., 0].astype(np.float32),
                part[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            for part in np.array_split(grid, len(grid) // 30000 + 1)
        ]
    ).astype(np.float32)
    inner = profile[:, margin:-margin]
    peak = inner.argmax(axis=1)
    rows = np.arange(len(profile))
    top = inner[rows, peak]
    # The darkest sample of each side: a kerb or advert is bright on one only.
    away = offsets[None] - (peak - radius)[:, None]
    reach = widest[:, None]
    left = np.where((away < 0) & (away >= -reach), profile, 255)
    right = np.where((away > 0) & (away <= reach), profile, 255)
    base = np.maximum(left.min(axis=1), right.min(axis=1))
    contrast = top - base
    weight = np.clip(profile - (base + 0.5 * contrast)[:, None], 0, None)
    near = np.abs(away) <= reach
    width = ((weight > 0) & near).sum(axis=1)
    weight *= near
    distance = (weight * offsets).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-6)
    bad = (contrast < MIN_CONTRAST) | (width > widest)
    return np.where(bad, np.nan, distance)


def refine_on_lines(image, H, pitch: Pitch, boxes=None, radius: int = 12, samples=None):
    """Image-to-pitch mapping aligned with the visible lines, or None.

    `H` must already be within about `radius` pixels of the truth. None means
    too few lines were found to improve on it, never that `H` is wrong.
    """
    height, width = image.shape[:2]
    points, tangents = line_samples(pitch) if samples is None else samples
    white = _whiteness(image, boxes)
    centre, scale = np.array([width / 2, height / 2]), width / 2
    current = np.asarray(H, float)
    residual = None
    for reach in (radius, max(4, radius // 2), 4, 4):
        try:
            inverse = np.linalg.inv(current)
        except np.linalg.LinAlgError:
            return None
        pixels, ahead = (
            project(inverse, points),
            project(inverse, points + 0.1 * tangents),
        )
        depth = np.column_stack((points, np.ones(len(points)))) @ inverse[2]
        ground = depth * np.sign(inverse[2] @ current @ [width / 2, height, 1.0]) > 0
        along = ahead - pixels
        size = np.linalg.norm(along, axis=1)
        # Beyond about 1 px per 10 cm, neighbouring samples merge far away.
        seen = (
            ground
            & np.isfinite(size)
            & (size > 0.2)
            & (pixels > reach).all(axis=1)
            & (pixels < [width - reach, height - reach]).all(axis=1)
        )
        if seen.sum() < MIN_MATCHES:
            return None
        p, tangent = pixels[seen], along[seen] / size[seen, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        # Pixels per metre across the line, foreshortening included.
        sideways = points[seen] + 0.1 * tangents[seen][:, ::-1] * [-1, 1]
        across = np.abs(((project(inverse, sideways) - p) * normal).sum(axis=1)) * 10
        widest = np.clip(MAX_LINE_M * across, 6, 40)
        d = _measure(white, p, normal, reach, widest)
        found = np.isfinite(d)
        if found.sum() < MIN_MATCHES or found.mean() < MIN_MATCHED_SHARE:
            return None
        # The prediction as weak observations spread over the whole image.
        gx, gy = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 5))
        gx, gy = gx.ravel(), gy.ravel() * height / width
        zero, one = np.zeros(len(gx)), np.ones(len(gx))
        hold = np.concatenate(
            (
                np.column_stack(
                    (gx, gy, one, zero, zero, zero, -gx * gx, -gx * gy)
                ),
                np.column_stack(
                    (zero, zero, zero, gx, gy, one, -gx * gy, -gy * gy)
                ),
            )
        )
        prior = hold.T @ hold * PRIOR_WEIGHT * found.sum() / len(hold)
        p, normal, d = p[found], normal[found], d[found]
        x, y = ((p - centre) / scale).T
        nx, ny = normal.T
        # Small image-space homography: move each point onto its line only
        # across the line, since nothing is known along it.
        radial = nx * x + ny * y
        A = np.column_stack(
            (nx * x, nx * y, nx, ny * x, ny * y, ny, -radial * x, -radial * y)
        )
        b = d / scale
        step = np.zeros(8)
        for _ in range(8):
            r = np.abs(A @ step - b) * scale
            cut = max(MIN_CUT_PX, 3 * np.median(r))
            w = np.where(r < cut, (1 - (r / cut) ** 2) ** 2, 0)
            normal_eq = (A * w[:, None]).T @ A + prior
            step = np.linalg.solve(normal_eq, (A * w[:, None]).T @ b)
        residual = np.median(np.abs(A @ step - b)) * scale
        N = np.array(
            [[1 / scale, 0, -centre[0] / scale], [0, 1 / scale, -centre[1] / scale]]
            + [[0, 0, 1]]
        )
        G = np.array(
            [
                [1 + step[0], step[1], step[2]],
                [step[3], 1 + step[4], step[5]],
                [step[6], step[7], 1],
            ]
        )
        current = current @ np.linalg.inv(np.linalg.inv(N) @ G @ N)
        current = current / current[2, 2]
        if not np.isfinite(current).all():
            return None
    return current if residual <= MAX_MEDIAN_PX else None
