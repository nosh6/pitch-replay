"""Seekable, window-relative BGR video reader."""

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator
import cv2
import numpy as np
from ..tracking import frame_range


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    n_frames: int
    width: int
    height: int


class VideoReader:
    """Frames of a window, numbered from zero.

    `every` keeps one source frame in N. Frame numbers, count and rate then
    describe the kept frames; `first` remains a source frame number.
    """

    def __init__(
        self,
        path: Path,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: int = 1,
    ):
        if every < 1:
            raise ValueError("every must be at least 1")
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"Unreadable video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            self.close()
            raise ValueError(f"Unreadable video frame rate: {path}")
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            self.first, stop = frame_range(n, fps, start_s, end_s)
        except Exception:
            self.close()
            raise
        self.every = every
        self.start_s = self.first / fps
        self.info = VideoInfo(
            self.path,
            fps / every,
            -(-(stop - self.first) // every),
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._next = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._cap.release()

    def read(self, frame: int) -> np.ndarray:
        if not 0 <= frame < self.info.n_frames:
            raise IndexError(f"frame outside video window: {frame}")
        source = self.first + frame * self.every
        # Decoding a few skipped frames is much cheaper than seeking.
        if 0 <= source - self._next < 2 * self.every and self._next >= 0:
            while self._next < source:
                self._cap.grab()
                self._next += 1
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, source)
        ok, image = self._cap.read()
        if not ok:
            raise ValueError(f"Cannot decode video frame {source}: {self.path}")
        self._next = source + 1
        return image

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for frame in range(self.info.n_frames):
            yield frame, self.read(frame)
