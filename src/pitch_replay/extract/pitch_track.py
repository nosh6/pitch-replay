"""Tracking on the pitch rather than in the image, with kit colours.

ByteTrack compares boxes between consecutive images, so a camera pan, a player
walking behind another or a scrum makes identities jump, even between teams.
Once the camera is mapped, distances in metres and shirt colours are available.
"""

from itertools import pairwise

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from ..tracking import Segment
from .calibration import FrameMapping, grass_mask
from .detect import DET_COLUMNS
from .kits import ROLE_CHANCES
from .light import light_gains, relight
from .video import VideoReader

# Shirt, shorts and socks, as shares of the box height.
BANDS = ((0.12, 0.36), (0.38, 0.55), (0.72, 0.95))
COLOUR_WEIGHT = np.repeat([1.0, 0.5, 0.35], 3)
MIN_PIXELS = 25
# Whole-body colour histogram, in CIELAB. Its shares hardly change when a player
# bends or kneels, unlike the band where an upright player shows a shirt.
L_EDGES = (20, 35, 50, 65, 80)
A_EDGES = (-8, 20)
B_EDGES = (-8, 12)
N_BINS = (len(L_EDGES) + 1) * (len(A_EDGES) + 1) * (len(B_EDGES) + 1)
N_LOOK = 3 * len(BANDS)
KIT_CERTAINTY = 0.9
READER_CERTAINTY = 0.8
SHIRT_GATE = 40.0  # CIELAB distance no single shirt covers, shade included
KIT_GAP = 22.0  # nearer than this, two shirt clusters are one kit in two lights
KIT_MARGIN = 14.0  # a shirt this much nearer to one kit certainly wears it
COLOUR_SPREAD = 10.0
# A box bottom is less certain along the camera axis than across it.
SPREAD_M = np.array([0.35, 0.6])
DRIFT_MPS = 1.6
MAX_SPEED = 9.0
STRONG = 0.5
START = 0.4
ONLINE_GAP_S = 1.0
LINK_GAP_S = 4.0
LINK_COST = 12.0
MIN_TRACK_S = 0.3
WEAK_RUN_S = 0.5  # longer on weak boxes alone, a track may have changed owner
STILL_GAP_S = 0.2
STILL_OVERLAP = 0.7
UNSURE_KIT = 4.0  # cost of a box that shows no clear kit, for a track that has one


def look_at_people(dets: pd.DataFrame, reader: VideoReader) -> np.ndarray:
    """What each box shows: CIELAB medians of its bands, then a colour histogram.

    Medians are NaN where nothing is visible, and the histogram sums to one.
    """
    looks = np.full((len(dets), N_LOOK + N_BINS), np.nan)
    rows = {int(f): i for f, i in dets.groupby("frame").indices.items()}
    corners = dets[["x1", "y1", "x2", "y2"]].to_numpy(float)
    for frame in sorted(rows):
        index, image = rows[frame], reader.read(frame)
        gains = light_gains(image, corners[index])
        for i, gain in zip(index, gains):
            x1, y1, x2, y2 = corners[i]
            body = image[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)]
            if body.size:
                visible = grass_mask(body) == 0
                _hide(visible, corners[index], y2, max(0, int(x1)), max(0, int(y1)))
                if visible.sum() >= 2 * MIN_PIXELS:
                    looks[i, N_LOOK:] = _histogram(_lab(relight(body, gain))[visible])
            for band, (top, bottom) in enumerate(BANDS):
                left, right = int(x1 + 0.2 * (x2 - x1)), int(x2 - 0.2 * (x2 - x1))
                upper, lower = (int(y1 + v * (y2 - y1)) for v in (top, bottom))
                left, upper = max(0, left), max(0, upper)
                crop = image[upper:lower, left:right]
                if crop.size == 0:
                    continue
                body = grass_mask(crop) == 0
                keep = body.copy()
                _hide(keep, corners[index], y2, left, upper)
                if keep.sum() < MIN_PIXELS:
                    # A mixture still tells a white shirt from a dark one, and
                    # knowing nothing lets a track walk off with the opponent.
                    keep = body if band == 0 else keep
                if keep.sum() < MIN_PIXELS:
                    continue
                looks[i, 3 * band : 3 * band + 3] = np.median(
                    _lab(relight(crop, gain))[keep], axis=0
                )
    return looks


def _lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def _hide(mask, boxes, bottom, left, upper):
    """Clear what people nearer the camera cover."""
    for a, b, c, d in boxes[boxes[:, 3] > bottom + 3]:
        mask[
            max(0, int(b) - upper) : max(0, int(d) - upper),
            max(0, int(a) - left) : max(0, int(c) - left),
        ] = False


def _histogram(lab):
    code = np.digitize(lab[:, 0], L_EDGES)
    code = code * (len(A_EDGES) + 1) + np.digitize(lab[:, 1], A_EDGES)
    code = code * (len(B_EDGES) + 1) + np.digitize(lab[:, 2], B_EDGES)
    return np.bincount(code, minlength=N_BINS) / len(lab)


def person_kits(dets: pd.DataFrame, looks: np.ndarray) -> np.ndarray:
    """Kit number of each person, or -1 when in doubt.

    Clearly visible, upright people teach what each kit looks like as a whole,
    which then recognises players who bend, kneel or push. A `KitReader` run
    before tracking leaves its own answers in the columns ROLE_CHANCES.
    """
    if set(ROLE_CHANCES) <= set(dets.columns):
        chance = dets[ROLE_CHANCES].to_numpy(float)
        return np.where(chance.max(axis=1) >= READER_CERTAINTY, chance.argmax(axis=1), -1)
    kits = shirt_kits(looks)
    tall = (dets.y2 - dets.y1) > 1.9 * (dets.x2 - dets.x1)
    # Scaled so that the default penalty still allows confident answers.
    shares = 4 * np.sqrt(looks[:, N_LOOK:])
    known = np.isfinite(shares).all(axis=1)
    teach = np.flatnonzero(
        known & (kits >= 0) & tall.to_numpy() & (dets.confidence >= 0.6).to_numpy()
    )
    names, counts = np.unique(kits[teach], return_counts=True)
    teach = teach[np.isin(kits[teach], names[counts >= 20])]
    if len(np.unique(kits[teach])) < 2:
        return kits
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(shares[teach], kits[teach])
    chance = model.predict_proba(shares[known])
    guess = model.classes_[chance.argmax(axis=1)]
    result = np.full(len(kits), -1)
    result[known] = np.where(chance.max(axis=1) >= KIT_CERTAINTY, guess, -1)
    return result


def shirt_kits(looks: np.ndarray) -> np.ndarray:
    """Kit number from the shirt alone, or -1 when it could be of two kits."""
    shirts = looks[:, :3]
    known = np.flatnonzero(np.isfinite(shirts).all(axis=1))
    kits = np.full(len(looks), -1)
    if len(known) < 30 or len(np.unique(shirts[known], axis=0)) < 3:
        return kits
    # Two teams and the officials; clusters of one kit in sun and shade merge.
    centres = (
        KMeans(n_clusters=3, random_state=0, n_init=5)
        .fit(shirts[known])
        .cluster_centers_
    )
    names = np.arange(3)
    for a in range(3):
        for b in range(a + 1, 3):
            if np.linalg.norm(centres[a] - centres[b]) < KIT_GAP:
                names[names == names[b]] = names[a]
    distance = np.linalg.norm(shirts[known][:, None] - centres[None], axis=2)
    nearest = distance.argmin(axis=1)
    kit = names[nearest]
    others = np.where(names[None] == kit[:, None], np.inf, distance).min(axis=1)
    sure = others - distance.min(axis=1) > KIT_MARGIN
    kits[known[sure]] = kit[sure]
    return kits


def ground_points(dets: pd.DataFrame, mappings: list[FrameMapping]) -> np.ndarray:
    """Where each person stands, in metres, guessing feet hidden by someone nearer.

    A referee behind a player shows only a torso: the box ends at the player's
    head, which projects metres too far away. Their height gives the feet back.
    """
    corners = dets[["x1", "y1", "x2", "y2"]].to_numpy(float)
    points, scale = np.full((len(dets), 2), np.nan), np.full(len(dets), np.nan)
    groups = {int(f): i for f, i in dets.groupby("frame").indices.items()}

    def foot(mapping, box, bottom):
        middle = (box[:, 0] + box[:, 2]) / 2
        at = mapping.to_pitch(np.column_stack((middle, bottom)))
        side = mapping.to_pitch(np.column_stack((middle + 10, bottom)))
        return at, 10 / np.linalg.norm(side - at, axis=1)

    hidden = np.zeros(len(dets), bool)
    for frame, index in groups.items():
        if not mappings[frame].usable:
            continue
        box = corners[index]
        points[index], scale[index] = foot(mappings[frame], box, box[:, 3])
        middle = (box[:, 0] + box[:, 2]) / 2
        for n, i in enumerate(index):
            inside = (box[:, 0] < middle[n]) & (middle[n] < box[:, 2])
            nearer = (box[:, 3] > box[n, 3] + 5) & (box[:, 1] < box[n, 3])
            hidden[i] = (inside & nearer).any()
    height = corners[:, 3] - corners[:, 1]
    tall = height / scale
    seen = np.isfinite(tall) & ~hidden
    if seen.sum() < 20:
        return points
    usual = np.percentile(tall[seen], 60)  # crouching players pull the median down
    for frame, index in groups.items():
        if not mappings[frame].usable:
            continue
        short = index[hidden[index] & (tall[index] < 0.8 * usual)]
        if not len(short):
            continue
        box, bottom = corners[short], corners[short, 3]
        for _ in range(4):
            _, size = foot(mappings[frame], box, bottom)
            bottom = box[:, 1] + usual * size
        points[short], _ = foot(mappings[frame], box, bottom)
    return points


def _colour_gap(a, b):
    """Mean weighted distance over the bands both show, and the shirts' distance."""
    gap = np.abs(a[:, None] - b[None])
    known = np.isfinite(gap)
    weight = known * COLOUR_WEIGHT
    total = weight.sum(axis=2)
    square = (np.where(known, gap, 0) ** 2 * weight).sum(axis=2) * 3
    mean = np.sqrt(square / np.where(total > 0, total, 1))
    shirt = np.sqrt((gap[..., :3] ** 2).sum(axis=2))
    return np.where(total > 0, mean, COLOUR_SPREAD), shirt


class _Track:
    def __init__(self, frame, row, point, look, box, kit):
        self.votes = np.zeros(3)
        if kit >= 0:
            self.votes[kit] += 1
        self.rows, self.frames, self.points = [row], [frame], [point]
        self.look, self.box = look.copy(), box
        self.speed = np.zeros(2)

    @property
    def kit(self):
        return _kit(self.votes)

    def add(self, frame, row, point, look, box, kit, fps):
        if kit >= 0:
            self.votes[kit] += 1
        self.rows.append(row)
        self.frames.append(frame)
        self.points.append(point)
        fresh = np.isfinite(look)
        old = np.isfinite(self.look)
        self.look = np.where(
            fresh & old,
            self.look + (look - self.look) / min(len(self.rows), 100),
            np.where(old, self.look, look),
        )
        self.box = box
        # Half a second of path: single steps are mostly box jitter.
        back = np.searchsorted(self.frames, frame - round(fps / 2))
        elapsed = (frame - self.frames[back]) / fps
        if elapsed >= 0.2:
            self.speed = (point - self.points[back]) / elapsed
            norm = np.linalg.norm(self.speed)
            self.speed *= min(1.0, MAX_SPEED / max(norm, 1e-9))

    def predict(self, frame, fps):
        gap = (frame - self.frames[-1]) / fps
        # Motion fades: nobody keeps running straight behind a scrum.
        return self.points[-1] + self.speed * min(gap, 0.5), gap


def _kit(votes, least=3):
    """The kit a track wears, once `least` clear views agree."""
    best = int(votes.argmax())
    return best if votes[best] >= least and votes[best] >= 0.7 * votes.sum() else -1


def _pair_cost(expected, gap, point, colour, shirt, clash, same):
    # One kit still varies with pose and shade; only an unknown kit needs the gate.
    colour = np.where(same, np.minimum(colour, COLOUR_SPREAD), colour)
    shirt = np.where(same, 0, shirt)
    offset = point - expected
    distance = np.linalg.norm(offset, axis=-1)
    spread = SPREAD_M + DRIFT_MPS * gap[..., None]
    cost = ((offset / spread) ** 2).sum(axis=-1) + (colour / COLOUR_SPREAD) ** 2
    blocked = (distance > 1.2 + MAX_SPEED * 0.7 * gap) | (shirt > SHIRT_GATE) | clash
    return np.where(blocked | ~np.isfinite(cost), 1e6, cost)


def _overlap(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    area = [(v[:, 2:] - v[:, :2]).prod(axis=1) for v in (a, b)]
    return shared / (area[0][:, None] + area[1][None] - shared + 1e-9)


def _clash(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a >= 0) & (b >= 0) & (a != b)


def _online(frames, groups, boxes, confidence, points, looks, kits, fps):
    live, done = [], []
    for frame in frames:
        done += [t for t in live if frame - t.frames[-1] > ONLINE_GAP_S * fps]
        live = [t for t in live if frame - t.frames[-1] <= ONLINE_GAP_S * fps]
        index = groups.get(frame, np.empty(0, int))
        index = index[np.isfinite(points[index]).all(axis=1)]
        free = list(range(len(live)))
        taken = []
        for chosen in (
            index[confidence[index] >= STRONG],
            index[confidence[index] < STRONG],
        ):
            if not free or not len(chosen):
                continue
            states = [live[k].predict(frame, fps) for k in free]
            expected = np.array([s[0] for s in states])[:, None]
            gap = np.array([s[1] for s in states])[:, None]
            colour, shirt = _colour_gap(
                np.array([live[k].look for k in free]), looks[chosen]
            )
            worn = np.array([[live[k].kit] for k in free])
            seen = kits[chosen][None]
            same = (worn >= 0) & (worn == seen)
            cost = _pair_cost(
                expected,
                gap,
                points[chosen][None],
                colour,
                shirt,
                # Once lost from view, only a clear kit tells who came back.
                _clash(worn, seen) | (~same & (gap > STILL_GAP_S)),
                same,
            )
            cost = cost + UNSURE_KIT * ((worn >= 0) & (seen < 0))
            overlap = _overlap(np.array([live[k].box for k in free]), boxes[chosen])
            recent = gap <= 3 / fps
            cost = cost + np.where(recent & (cost < 1e6), 4 * (1 - overlap), 2)
            matched = set()
            for a, b in zip(*linear_sum_assignment(np.minimum(cost, 30))):
                if cost[a, b] < 25:
                    row = chosen[b]
                    live[free[a]].add(
                        frame,
                        row,
                        points[row],
                        looks[row],
                        boxes[row],
                        kits[row],
                        fps,
                    )
                    matched.add(free[a])
                    taken.append(row)
            free = [k for k in free if k not in matched]
        for row in np.setdiff1d(index, taken):
            if confidence[row] < START:
                continue
            # A second box on somebody already tracked is not a new person.
            if taken and _overlap(boxes[[row]], boxes[taken]).max() > 0.65:
                continue
            live.append(
                _Track(frame, row, points[row], looks[row], boxes[row], kits[row])
            )
            taken.append(row)
    return done + live


def _solid(tracks, confidence, looks, kits, boxes, fps):
    """Keep weak boxes that sit still or briefly bridge two clear views.

    Tracks go wrong on them: a head above a team-mate, half a player behind
    another. When such a box also jumps, whoever is there next may be another
    person, so the track is cut and left to `_link`.
    """
    pieces = []
    for track in tracks:
        rows, frames = np.asarray(track.rows), np.asarray(track.frames)
        keep = confidence[rows] >= STRONG
        if not keep.any():
            continue
        clear = np.flatnonzero(keep)
        for a, b in pairwise(clear):
            if frames[b] - frames[a] <= WEAK_RUN_S * fps:
                keep[a:b] = True
        before, after = boxes[rows[:-1]], boxes[rows[1:]]
        still = np.diff(frames) <= max(1, STILL_GAP_S * fps)
        still &= (
            np.array(
                [_overlap(p[None], q[None])[0, 0] for p, q in zip(before, after)], float
            ).reshape(-1)
            > STILL_OVERLAP
        )
        for k in range(1, len(rows)):
            keep[k] |= keep[k - 1] and still[k - 1]
        for k in range(len(rows) - 2, -1, -1):
            keep[k] |= keep[k + 1] and still[k]
        kept = np.flatnonzero(keep)
        apart = np.diff(kept) > 1
        apart |= np.diff(frames[kept]) > WEAK_RUN_S * fps
        for part in np.split(kept, np.flatnonzero(apart) + 1):
            piece = None
            for k in part:
                row = rows[k]
                view = (frames[k], row, track.points[k], looks[row], boxes[row])
                if piece is None:
                    piece = _Track(*view, kits[row])
                else:
                    piece.add(*view, kits[row], fps)
            pieces.append(piece)
    return pieces


def _link(tracks, looks, fps):
    """Join fragments end to start, cheapest first, never two at the same time."""
    if len(tracks) < 2:
        return tracks
    tracks = sorted(tracks, key=lambda t: t.frames[0])
    typical = np.array([_typical(looks[t.rows]) for t in tracks])
    colour, shirt = _colour_gap(typical, typical)
    first = np.array([t.frames[0] for t in tracks])
    last = np.array([t.frames[-1] for t in tracks])
    gap = (first[None] - last[:, None]) / fps
    near = np.clip(gap, 0, None)
    ends = np.array([t.points[-1] for t in tracks])
    speeds = np.array([t.speed for t in tracks])
    expected = ends[:, None] + speeds[:, None] * np.minimum(near, 0.5)[..., None]
    starts = np.array([t.points[0] for t in tracks])[None]
    kit = np.array([_kit(t.votes, 1) for t in tracks])
    # A fragment whose shirt was never clear may be anybody: a broken track
    # costs less than one that changes team.
    clash = kit[:, None] != kit[None]
    # A long wait must not open the whole pitch.
    cost = _pair_cost(
        expected,
        np.minimum(near, 1.5),
        starts,
        colour,
        shirt,
        clash,
        ~clash & (kit[None] >= 0),
    )
    cost = np.where((gap > 0) & (gap <= LINK_GAP_S), cost + near, np.inf)
    chain = list(range(len(tracks)))  # which chain each fragment belongs to
    votes = [t.votes.copy() for t in tracks]
    followed, preceded = set(), set()
    for a, b in zip(*np.unravel_index(np.argsort(cost, axis=None), cost.shape)):
        if cost[a, b] >= LINK_COST:
            break
        one, two = chain[a], chain[b]
        if (
            a in followed
            or b in preceded
            or _clash(_kit(votes[one], 1), _kit(votes[two], 1))
        ):
            continue
        followed.add(a)
        preceded.add(b)
        votes[one] = votes[one] + votes[two]
        chain = [one if c == two else c for c in chain]
    joined = {}
    for track, c in zip(tracks, chain):
        if c not in joined:
            joined[c] = track
            continue
        joined[c].rows += track.rows
        joined[c].frames += track.frames
        joined[c].points += track.points
    return list(joined.values())


def _typical(looks):
    known = np.isfinite(looks)
    with np.errstate(all="ignore"):
        return np.array(
            [
                np.median(looks[known[:, k], k]) if known[:, k].any() else np.nan
                for k in range(looks.shape[1])
            ]
        )


def track_on_pitch(
    dets: pd.DataFrame,
    fps: float,
    segments: list[Segment],
    mappings: list[FrameMapping],
    looks: np.ndarray,
    points: np.ndarray | None = None,
) -> pd.DataFrame:
    """People boxes with a `track_id` and the ground point `foot_x`, `foot_y`.

    `dets` holds people only and is aligned row by row with `looks`.
    """
    dets = dets.reset_index(drop=True)
    points = ground_points(dets, mappings) if points is None else points
    kits = person_kits(dets, looks)
    looks = looks[:, :N_LOOK]
    boxes = dets[["x1", "y1", "x2", "y2"]].to_numpy(float)
    confidence = dets.confidence.to_numpy(float)
    groups = {int(f): i for f, i in dets.groupby("frame").indices.items()}
    parts, number = [], 0
    for segment in segments:
        if not segment.usable:
            continue
        frames = range(segment.start_frame, segment.end_frame + 1)
        found = _online(frames, groups, boxes, confidence, points, looks, kits, fps)
        found = _solid(found, confidence, looks, kits, boxes, fps)
        for track in _link(found, looks, fps):
            if len(track.rows) < MIN_TRACK_S * fps:
                continue
            number += 1
            part = dets.iloc[track.rows].copy()
            part["track_id"] = number
            part[["foot_x", "foot_y"]] = points[track.rows]
            parts.append(part)
    columns = [*DET_COLUMNS, "track_id", "foot_x", "foot_y"]
    if not parts:
        return pd.DataFrame(columns=columns).astype({"track_id": "int64"})
    result = pd.concat(parts, ignore_index=True)[columns]
    return result.sort_values(["frame", "track_id"], ignore_index=True)
