"""Read the numbers on players' backs, when the optional reader is installed.

`rapidocr-onnxruntime` (Apache-2.0, weights included) only recognises here: the
place of the number in the box is known, so its slower text detector is not used.
"""

import re
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from . import import_openvino

# Where a number sits in the box of an upright person.
TOP, BOTTOM, SIDE = 0.17, 0.42, 0.2
MIN_HEIGHT = 90  # pixels; below, digits are a few pixels wide
MIN_CONFIDENCE = 0.5
MAX_COVERED = 0.5  # share of the number zone behind somebody nearer
FAST_WIDTH, FULL_WIDTH = 96, 320
LARGEST = 23  # a rugby match squad


def _covered(boxes, i):
    x1, y1, x2, y2 = boxes[i]
    width, height = x2 - x1, y2 - y1
    left, right = x1 + SIDE * width, x2 - SIDE * width
    top, bottom = y1 + TOP * height, y1 + BOTTOM * height
    nearer = boxes[boxes[:, 3] > y2 + 3]
    wide = np.minimum(nearer[:, 2], right) - np.maximum(nearer[:, 0], left)
    high = np.minimum(nearer[:, 3], bottom) - np.maximum(nearer[:, 1], top)
    shared = np.clip(wide, 0, None) * np.clip(high, 0, None)
    return shared.max(initial=0) / ((right - left) * (bottom - top))


class NumberReader:
    """Numbers and certainties for the boxes of one image; -1 when unread."""

    def __init__(self, threads: int = 4):
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            self._recognise = None
            return
        self._recognise = RapidOCR(intra_op_num_threads=threads).text_rec
        try:
            openvino = import_openvino()
        except ImportError:
            return
        # The same network and answers, more than twice as fast.
        models = Path(find_spec("rapidocr_onnxruntime").origin).parent / "models"
        network = openvino.Core().compile_model(
            next(models.glob("*_rec_*.onnx")),
            "CPU",
            {
                "INFERENCE_NUM_THREADS": threads,
                "NUM_STREAMS": 1,
                "ENABLE_CPU_PINNING": False,  # or parallel clips share one core
                "INFERENCE_PRECISION_HINT": "f32",
            },
        )
        self._recognise.session = lambda batch: [network(batch)[0]]

    def read(self, image, boxes, confidence):
        numbers, scores = np.full(len(boxes), -1.0), np.zeros(len(boxes))
        if self._recognise is None:
            return numbers, scores
        rows, crops = [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            width, height = x2 - x1, y2 - y1
            if (
                height < MIN_HEIGHT
                or height < 1.4 * width
                or confidence[i] < MIN_CONFIDENCE
                or y1 < 0
            ):
                continue
            if _covered(boxes, i) > MAX_COVERED:
                continue
            crop = image[
                int(y1 + TOP * height) : int(y1 + BOTTOM * height),
                max(0, int(x1 + SIDE * width)) : int(x2 - SIDE * width),
            ]
            if min(crop.shape[:2]) < 8:
                continue
            scale = 64 / crop.shape[0]
            crop = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            crops.append(cv2.copyMakeBorder(crop, 0, 0, 8, 8, cv2.BORDER_REPLICATE))
            rows.append(i)
        if crops:
            # Most backs show no number: a narrow input, four times faster but
            # less exact, tells which ones deserve the reader's normal width.
            self._recognise.rec_image_shape = [3, 48, FAST_WIDTH]
            first = self._recognise(crops)[0]
            keep = [k for k, (text, _) in enumerate(first) if re.search(r"\d", text)]
            rows, crops = [rows[k] for k in keep], [crops[k] for k in keep]
        if crops:
            self._recognise.rec_image_shape = [3, 48, FULL_WIDTH]
            for i, (text, score) in zip(rows, self._recognise(crops)[0]):
                if re.fullmatch(r"[1-9]\d?", text) and int(text) <= LARGEST:
                    numbers[i], scores[i] = int(text), float(np.mean(score))
        return numbers, scores
