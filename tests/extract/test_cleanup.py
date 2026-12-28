import numpy as np
import pandas as pd
from pitch_replay.extract.cleanup import clean_tracks
from pitch_replay.tracking import Segment


def pos(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "segment_id"])


def test_jump_removed():
    p = pos([(f, 1, x, 0, 0) for f, x in enumerate([0, 0.1, 50, 0.3, 0.4])])
    out = clean_tracks(p, 10, [Segment(0, 4, True)], smooth_s=0, carry_s=0)
    assert out.frame.tolist() == [0, 1, 3, 4]


def test_smoothing_reduces_jitter_keeps_mean():
    p = pos([(f, 1, 0.04 * (-1) ** f, 0, 0) for f in range(100)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)])
    assert out.x.std() < p.x.std() / 2 and abs(out.x.mean() - p.x.mean()) < 0.005


def test_carry_forward_is_unobserved_and_bounded():
    out = clean_tracks(
        pos([(f, 1, f * 0.1, 0, 0) for f in range(4)]),
        10,
        [Segment(0, 39, True)],
        smooth_s=0,
    )
    carried = out.loc[~out.observed]
    assert carried.frame.tolist() == list(range(4, 24))
    np.testing.assert_allclose(carried.x, 0.3)
    assert carried.confidence.eq(0).all()


def test_no_carry_across_segments():
    out = clean_tracks(
        pos([(f, 1, 0, 0, 0) for f in range(4)]),
        10,
        [Segment(0, 3, True), Segment(4, 7, False), Segment(8, 10, True)],
    )
    assert out.frame.max() == 3


def test_first_bad_projection_does_not_poison_following_track():
    p = pos([(0, 1, 15, 0, 0)] + [(f, 1, 0.05 * f, 0, 0) for f in range(1, 100)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)], smooth_s=0, carry_s=0)
    assert out.frame.tolist() == list(range(1, 100))


def test_short_tracks_dropped_and_carry_requires_observed_duration():
    p = pos([(f, 1, 0.01 * f, 0, 0) for f in [0, 1, 2]] + [(0, 2, 0, 0, 0)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)])
    assert out.track_id.unique().tolist() == [1] and out.observed.all()
