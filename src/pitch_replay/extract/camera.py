"""Automatic calibration for a camera that turns and zooms but never moves.

The main broadcast camera stands on a fixed platform. Once its position and lens
are known, a frame has four unknowns (three rotations and the zoom) instead of
the eight of a free homography. Two sources give them:

- the static scene (stands, boards, painted logos), matched with frames that are
  already solved. It works far from any line and rejects other cameras;
- the painted lines, which remove the error that matching accumulates.

"Centred" coordinates have their origin in the middle of the image and half the
image width as unit. "Ideal" ones also have the lens distortion removed.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..sports import Pitch
from .homography import Lens
from .lines import MAX_LINE_M, _measure, _whiteness, line_samples


@dataclass(frozen=True)
class Camera:
    """Position in pitch metres (x right, y near, z down), lens and ground.

    The radial term is `k1 + k1_wide / focal**2`: zooming out bends lines more.
    Pitches are domed for drainage. Seen from a low camera, `crown` metres in
    the middle shift the far lines by several pixels, so it is part of the fit.
    `right_in_goal` is for grounds whose two in-goals differ in depth.
    """

    centre: tuple[float, float, float]
    k1: float
    pitch: Pitch
    k1_wide: float = 0.0
    crown: float = 0.0
    right_in_goal: float | None = None

    def lens(self, focal, width, height):
        return Lens(self.k1 + self.k1_wide / focal**2, width, height)

    def ground(self, points):
        """Pitch points raised onto the domed surface, relative to the camera."""
        points = np.asarray(points, float).reshape(-1, 2)
        rise = self.crown * (1 - (2 * points[:, 1] / self.pitch.width) ** 2)
        return np.column_stack((points, -np.maximum(rise, 0))) - self.centre

    def to_json(self):
        return {**asdict(self), "centre": list(self.centre)}

    @classmethod
    def from_json(cls, data):
        data = dict(data, centre=tuple(data["centre"]), pitch=Pitch(**data["pitch"]))
        return cls(**data)


@dataclass
class Pose:
    """`rotation` takes pitch axes to camera axes (x right, y down, z ahead)."""

    rotation: np.ndarray
    focal: float  # in half image widths

    def moved(self, delta):
        turn = Rotation.from_rotvec(delta[:3]).as_matrix()
        return Pose(turn @ self.rotation, float(self.focal * np.exp(delta[3])))

    @property
    def angles(self):
        """Pan (right positive), tilt (down positive) and roll, in degrees."""
        ahead = self.rotation[2]
        pan = np.arctan2(ahead[0], -ahead[1])
        tilt = np.arcsin(np.clip(ahead[2], -1, 1))
        level = np.array([np.cos(pan), np.sin(pan), 0.0])
        roll = np.arctan2(self.rotation[1] @ level, self.rotation[0] @ level)
        return np.degrees([pan, tilt, roll])


def centred(pixels, width, height):
    """Pixels to the lens axes, still distorted."""
    return (np.asarray(pixels, float) - [width / 2, height / 2]) / (width / 2)


def straighten(points, camera, focal):
    """Centred coordinates to ideal ones, for the distortion at this zoom."""
    k = camera.k1 + camera.k1_wide / focal**2
    return points * (1 + k * (points**2).sum(axis=1, keepdims=True))


def project_pitch(camera: Camera, pose: Pose, points, width, height):
    """Pitch points to image pixels; NaN behind the camera or far outside."""
    q = camera.ground(points) @ pose.rotation.T
    with np.errstate(divide="ignore", invalid="ignore"):
        ideal = pose.focal * q[:, :2] / q[:, 2:]
    ideal[~((q[:, 2] > 1e-6) & (np.abs(ideal) < 2).all(axis=1))] = np.nan
    lens = camera.lens(pose.focal, width, height)
    return lens.distort(ideal * (width / 2) + [width / 2, height / 2])


def image_to_pitch(camera: Camera, pose: Pose, width, height):
    """Homography for undistorted pixels, as `FrameMapping.H` expects, or None.

    The dome is not a plane. Fitting the homography to the visible part of the
    surface keeps the difference to a few centimetres.
    """
    half = camera.pitch.playing_length / 2 + 3, camera.pitch.width / 2 + 3
    x, y = np.meshgrid(np.linspace(-half[0], half[0], 45), np.linspace(-half[1], half[1], 31))
    ground = np.column_stack((x.ravel(), y.ravel()))
    pixels = project_pitch(camera, pose, ground, width, height)
    margin = 0.05 * width
    seen = (
        np.isfinite(pixels).all(axis=1)
        & (pixels > -margin).all(axis=1)
        & (pixels < [width + margin, height + margin]).all(axis=1)
    )
    if seen.sum() < 8:
        return None
    ideal = camera.lens(pose.focal, width, height).undistort(pixels[seen])
    H, _ = cv2.findHomography(ideal, ground[seen], 0)
    return None if H is None else H / H[2, 2]


class LineSolver:
    """Fits a pose to the painted lines seen in an image."""

    def __init__(self, camera: Camera, step: float = 0.5):
        self.camera = camera
        self.points, self.tangents = line_samples(camera.pitch, step)
        if camera.right_in_goal is not None:
            goal = camera.pitch.length / 2
            beyond = self.points[:, 0] > goal + 0.01
            depth = camera.right_in_goal / camera.pitch.in_goal
            self.points[beyond, 0] = goal + (self.points[beyond, 0] - goal) * depth
        # One long line must not outvote the others: weights are per line.
        along_y = np.abs(self.tangents[:, 0]) < 0.5
        key = np.where(
            along_y, 1000 + np.round(self.points[:, 0]), np.round(self.points[:, 1])
        )
        self.line = np.unique(key, return_inverse=True)[1]
        self.along_y = along_y

    def _project(self, pose, points, width, height):
        return project_pitch(self.camera, pose, points, width, height)

    def measure(self, white, pose, radius):
        """Visible samples and their offset to a painted line, in pixels."""
        height, width = white.shape
        p = self._project(pose, self.points, width, height)
        q = self._project(pose, self.points + 0.1 * self.tangents, width, height)
        along = q - p
        size = np.linalg.norm(along, axis=1)
        seen = (
            np.isfinite(size)
            & (size > 0.1)
            & (p > radius).all(axis=1)
            & (p < [width - radius, height - radius]).all(axis=1)
        )
        ids = np.flatnonzero(seen)
        if not len(ids):
            return ids, np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        tangent = along[ids] / size[ids, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        side = self.points[ids] + 0.1 * self.tangents[ids][:, ::-1] * [-1, 1]
        beside = self._project(pose, side, width, height)
        across = np.abs(np.nansum((beside - p[ids]) * normal, axis=1)) * 10
        widest = np.clip(MAX_LINE_M * across, max(3, 6 * width / 1920), 40)
        offset = _measure(white, p[ids], normal, radius, widest)
        return ids, p[ids], normal, offset

    def solve(self, image, pose, boxes=None, radius=12, rays=None, hold=0.15):
        """Pose aligned with the lines, plus a quality report.

        `rays` are (pitch directions, centred image points) of matched scenery;
        they keep what the visible lines leave free. Returns (pose, report);
        the report holds the median error in pixels, the number of distinct
        lines supporting the pose, and the share of expected paint found.
        """
        height, width = image.shape[:2]
        white = _whiteness(image, boxes)
        half = width / 2
        start = pose
        for reach in (radius, max(4, radius // 2), 4):
            ids, p, normal, offset = self.measure(white, pose, reach)
            found = np.isfinite(offset)
            if found.sum() < 20:
                break
            keep, base, n = ids[found], p[found], normal[found]
            target = base + offset[found, None] * n
            count = np.bincount(self.line[keep], minlength=self.line.max() + 1)
            weight = np.sqrt(8 / np.maximum(count[self.line[keep]], 8))
            previous = pose

            def residuals(delta):
                moved = previous.moved(delta)
                q = self._project(moved, self.points[keep], width, height)
                line = np.nan_to_num(((q - target) * n).sum(axis=1), nan=50) * weight
                parts = [line, 20 * np.array(delta) * hold]
                if rays is not None:
                    seen = rays[0] @ moved.rotation.T
                    ideal = moved.focal * seen[:, :2] / seen[:, 2:]
                    seen_at = straighten(rays[1], self.camera, moved.focal)
                    pull = hold * np.sqrt(60 / max(len(ideal), 60))
                    parts.append(((ideal - seen_at) * half * pull).ravel())
                return np.concatenate(parts)

            fit = least_squares(
                residuals,
                np.zeros(4),
                x_scale=[0.01, 0.01, 0.01, 0.05],
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=25,
            )
            pose = previous.moved(fit.x)
        return pose, self.report(white, pose, start)

    def report(self, white, pose, start=None):
        ids, _, _, offset = self.measure(white, pose, 6)
        found = np.isfinite(offset)
        close = found & (np.abs(np.nan_to_num(offset, nan=99)) < 2.5)
        lines = self.line[ids]
        size = np.bincount(lines, minlength=self.line.max() + 1)
        good = np.bincount(lines[close], minlength=self.line.max() + 1)
        kept = np.flatnonzero((good >= 6) & (good >= 0.35 * size))
        first = np.array([np.flatnonzero(self.line == k)[0] for k in kept], int)
        return {
            "median_px": float(np.median(np.abs(offset[found])))
            if found.any()
            else float("nan"),
            "lines": len(kept),
            "directions": len(set(self.along_y[first])) if len(first) else 0,
            "share": float(close.sum() / max(len(ids), 1)),
            "samples": int(close.sum()),
        }


@dataclass(frozen=True)
class View:
    pose: Pose
    rays: np.ndarray  # directions of its features, in pitch axes
    features: np.ndarray


class Scenery:
    """Solved frames, matched by local features to orient new ones."""

    def __init__(self, camera: Camera, features: int = 1500):
        self.camera = camera
        self.sift = cv2.SIFT_create(nfeatures=features, contrastThreshold=0.02)
        self.views = []

    def describe(self, image, boxes=None, ignore=()):
        """Centred coordinates and descriptors, outside people and overlays."""
        height, width = image.shape[:2]
        mask = np.full((height, width), 255, np.uint8)
        for x1, y1, x2, y2 in [*(() if boxes is None else boxes), *ignore]:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keys, descriptors = self.sift.detectAndCompute(grey, mask)
        if descriptors is None or len(keys) < 8:
            return np.empty((0, 2)), np.empty((0, 128), np.float32)
        pixels = np.array([k.pt for k in keys])
        # RootSIFT compares better than raw SIFT with the same distance.
        d = np.sqrt(descriptors / (descriptors.sum(axis=1, keepdims=True) + 1e-7))
        return centred(pixels, width, height), d.astype(np.float32)

    def view(self, described, pose):
        points, descriptors = described
        ideal = straighten(points, self.camera, pose.focal)
        rays = np.column_stack((ideal / pose.focal, np.ones(len(ideal))))
        return View(pose, rays @ pose.rotation, descriptors)

    def add(self, described, pose):
        self.views.append(self.view(described, pose))

    def spread(self, count):
        """Views that together cover every direction and zoom, best first."""
        ahead = np.array([v.pose.rotation[2] for v in self.views])
        zoom = np.log([v.pose.focal for v in self.views])
        # Farthest-point selection; 0.35 of zoom counts like about 9 degrees.
        place = np.column_stack((ahead / 0.15, zoom / 0.35))
        chosen, apart = [], np.full(len(place), np.inf)
        while len(chosen) < min(count, len(place)):
            chosen.append(int(apart.argmax()))
            step = np.linalg.norm(place - place[chosen[-1]], axis=1)
            apart = np.minimum(apart, step)
        return chosen

    def nearest(self, pose, count):
        ahead = np.array([v.pose.rotation[2] for v in self.views])
        zoom = np.log([v.pose.focal / pose.focal for v in self.views])
        apart = np.degrees(np.arccos(np.clip(ahead @ pose.rotation[2], -1, 1)))
        return np.argsort(apart * pose.focal / 45 + np.abs(zoom))[:count]

    def locate(self, described, candidates, minimum=25, enough=120):
        """Best pose from candidate views, given as numbers or as `View`s.

        Returns (pose, inliers, rays) or None.
        """
        points, descriptors = described
        if len(points) < minimum:
            return None
        best = None
        matcher = cv2.BFMatcher()
        for i in candidates:
            view = i if isinstance(i, View) else self.views[i]
            rays, known, guess = view.rays, view.features, view.pose.focal
            if len(known) < minimum:
                continue
            pairs = matcher.knnMatch(descriptors, known, k=2)
            good = [
                m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.8 * m[1].distance
            ]
            if len(good) < minimum:
                continue
            a = np.array([m.queryIdx for m in good])
            b = np.array([m.trainIdx for m in good])
            # The lens term depends on the zoom being sought: two passes settle it.
            found = _orient(rays[b], straighten(points[a], self.camera, guess))
            if found is not None:
                guess = found[0].focal
                found = _orient(rays[b], straighten(points[a], self.camera, guess))
            if found is None:
                continue
            pose, inside = found
            if inside.sum() >= minimum and (best is None or inside.sum() > best[1]):
                best = pose, int(inside.sum()), (rays[b][inside], points[a][inside])
                if best[1] >= enough:
                    break
        return best


    def save(self, path):
        count = [len(v.rays) for v in self.views]
        np.savez_compressed(
            path,
            count=count,
            rotation=np.array([v.pose.rotation for v in self.views]),
            focal=np.array([v.pose.focal for v in self.views]),
            rays=np.concatenate([v.rays for v in self.views]).astype(np.float32),
            # RootSIFT components lie in 0..1 and lose nothing useful in 8 bits.
            features=np.concatenate(
                [np.clip(v.features * 255, 0, 255).round().astype(np.uint8) for v in self.views]
            ),
        )

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            ends = np.cumsum(data["count"])
            rays, features = data["rays"], data["features"]
            for i, end in enumerate(ends):
                part = slice(end - data["count"][i], end)
                pose = Pose(data["rotation"][i], float(data["focal"][i]))
                known = features[part].astype(np.float32) / 255
                self.views.append(View(pose, rays[part].astype(float), known))
        return self


class CameraTracker:
    """Follows the camera through a video, one frame after the other.

    Each frame is matched with the previous one, then with known views, and
    aligned with the painted lines. A frame that matches nothing comes from
    another camera, a replay effect or a graphic, and gets no pose.
    """

    WIDTH = 960  # lines measure to about 0.4 px here, and it is four times faster

    def __init__(self, camera: Camera, scenery: Scenery, ignore=(), retry: int = 3):
        self.camera, self.scenery = camera, scenery
        self.solver = LineSolver(camera)
        self.ignore = ignore  # overlays, as fractions of the image (x1, y1, x2, y2)
        self.retry = retry
        self.anchors = scenery.spread(40)
        self.last = None  # view of the previous solved frame
        self.missed = 0

    def step(self, image):
        """(pose, report) or None."""
        height, width = image.shape[:2]
        size = (self.WIDTH, round(height * self.WIDTH / width))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        overlays = [np.multiply(box, [*size, *size]) for box in self.ignore]
        # While away from the camera, look for it again only now and then.
        if self.last is None and self.missed % self.retry:
            self.missed += 1
            return None
        described = self.scenery.describe(small, ignore=overlays)
        found = None
        if self.last is not None:
            found = self.scenery.locate(described, [self.last], minimum=40)
            if found is None:
                nearest = self.scenery.nearest(self.last.pose, 4)
                found = self.scenery.locate(described, nearest)
        if found is None:
            found = self.scenery.locate(described, self.anchors, minimum=30)
            if found is not None:
                # A closer view gives more matches, spread over the whole image.
                nearest = self.scenery.nearest(found[0], 4)
                found = self.scenery.locate(described, nearest) or found
        solved = None if found is None else self._align(small, overlays, found)
        if solved is None:
            self.last, self.missed = None, self.missed + 1
            return None
        self.missed = 0
        self.last = self.scenery.view(described, solved[0])
        return solved

    def _align(self, small, overlays, found):
        pose, matches, rays = found
        pose, report = self.solver.solve(small, pose, overlays, radius=8, rays=rays)
        report["matches"] = matches
        two_ways = report["lines"] >= 3 and report["directions"] == 2
        good = two_ways and report["share"] > 0.35 and report["median_px"] < 1.5
        # Few lines in view: trust the scenery, if it is well supported and the
        # paint does not contradict it.
        fair = matches >= 80 and report["share"] > 0.25 and report["median_px"] < 2
        return (pose, report) if good or fair else None


def _orient(rays, ideal, tolerance=0.004, rounds=300):
    """Rotation and zoom from pitch directions seen at ideal points (RANSAC).

    Two correspondences are enough: the angle between two directions fixes the
    zoom, and the directions then fix the rotation.
    """
    rng = np.random.default_rng(0)
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    n = len(rays)
    i, j = rng.integers(0, n, (2, rounds))
    apart = np.linalg.norm(ideal[i] - ideal[j], axis=1) > 0.15
    i, j = i[apart], j[apart]
    if not len(i):
        return None
    cosine = (rays[i] * rays[j]).sum(axis=1)
    p, q = ideal[i], ideal[j]
    # Solve cos = (p.q + f^2) / sqrt((p.p + f^2)(q.q + f^2)) for F = f^2.
    pq, pp, qq, cc = (p * q).sum(1), (p * p).sum(1), (q * q).sum(1), cosine**2
    a, b, c = 1 - cc, 2 * pq - cc * (pp + qq), pq**2 - cc * pp * qq
    root = b**2 - 4 * a * c
    with np.errstate(all="ignore"):
        square = (-b + np.sqrt(root)) / (2 * a)
        focal = np.sqrt(square)
    ok = np.isfinite(focal) & (focal > 0.8) & (focal < 60)
    best = None
    for k in np.flatnonzero(ok):
        f = focal[k]
        seen = np.array([[*p[k] / f, 1.0], [*q[k] / f, 1.0]])
        seen /= np.linalg.norm(seen, axis=1, keepdims=True)
        world = np.array([rays[i[k]], rays[j[k]]])
        R = _frame(seen) @ _frame(world).T
        cam = rays @ R.T
        with np.errstate(all="ignore"):
            error = np.linalg.norm(f * cam[:, :2] / cam[:, 2:] - ideal, axis=1)
        inside = (cam[:, 2] > 0) & (error < tolerance)
        if best is None or inside.sum() > best[2].sum():
            best = R, f, inside
    if best is None or best[2].sum() < 6:
        return None
    pose, inside = Pose(best[0], float(best[1])), best[2]
    for _ in range(3):
        a, b = rays[inside], ideal[inside]

        def residuals(delta):
            moved = pose.moved(delta)
            cam = a @ moved.rotation.T
            return ((moved.focal * cam[:, :2] / cam[:, 2:] - b) / 0.001).ravel()

        fit = least_squares(residuals, np.zeros(4), loss="soft_l1", max_nfev=20)
        pose = pose.moved(fit.x)
        cam = rays @ pose.rotation.T
        with np.errstate(all="ignore"):
            error = np.linalg.norm(pose.focal * cam[:, :2] / cam[:, 2:] - ideal, axis=1)
        inside = (cam[:, 2] > 0) & (error < tolerance)
        if inside.sum() < 6:
            return None
    return pose, inside


def _frame(pair):
    """Orthonormal basis attached to two directions, as columns."""
    x = pair[0]
    z = np.cross(pair[0], pair[1])
    z = z / max(np.linalg.norm(z), 1e-12)
    return np.column_stack((x, np.cross(z, x), z))
