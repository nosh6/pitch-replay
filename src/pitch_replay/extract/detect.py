"""Replaceable detectors exchanging BGR input and plain detection tables."""

from pathlib import Path
from typing import Protocol
from collections.abc import Iterable
import cv2
import numpy as np
import pandas as pd
from . import import_openvino, import_ultralytics
from .device import select_device

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


class Detector(Protocol):
    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame: ...


class RFDetrDetector:
    def __init__(
        self,
        size: str = "nano",
        resolution: int = 768,
        device: str = "auto",
        person_conf: float = 0.3,
        ball_conf: float = 0.15,
        weights: Path | None = None,
        class_map: dict[int, str] | None = None,
        batch: int = 4,
    ):
        if size not in ("nano", "small", "medium", "large"):
            raise ValueError("Apache sizes: nano, small, medium, large")
        if batch < 1 or resolution < 1:
            raise ValueError("batch and resolution must be positive")
        self.size, self.resolution, self.device = size, resolution, device
        self.person_conf, self.ball_conf, self.weights = person_conf, ball_conf, weights
        self.class_map = (
            class_map if class_map is not None else {1: "person", 37: "ball"}
        )
        self.batch = batch
        self._model = None

    def _load(self):
        if self._model is None:
            import rfdetr

            cls = getattr(
                rfdetr,
                {
                    "nano": "RFDETRNano",
                    "small": "RFDETRSmall",
                    "medium": "RFDETRMedium",
                    "large": "RFDETRLarge",
                }[self.size],
            )
            kwargs = {
                "resolution": self.resolution,
                "device": select_device(self.device),
            }
            if self.weights is not None:
                kwargs["pretrain_weights"] = str(Path(self.weights).resolve())
            self._model = cls(**kwargs)
        return self._model

    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        rows, pending = [], []

        def flush():
            model = self._load()
            predictions = model.predict(
                [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in pending],
                threshold=min(self.person_conf, self.ball_conf),
            )
            if not isinstance(predictions, list):
                predictions = [predictions]
            for (f, _), det in zip(pending, predictions, strict=True):
                for box, conf, category in zip(det.xyxy, det.confidence, det.class_id):
                    role = self.class_map.get(int(category))
                    threshold = self.ball_conf if role == "ball" else self.person_conf
                    if (
                        role in ("person", "ball", "referee", "goalkeeper")
                        and conf >= threshold
                    ):
                        rows.append((f, *map(float, box), float(conf), role))
            pending.clear()

        for item in frames:
            pending.append(item)
            if len(pending) == self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class UltralyticsDetector:
    def __init__(
        self,
        weights: Path,
        device: str = "auto",
        imgsz: int = 1280,
        class_map: dict[int, str] | None = None,
    ):
        self.model = import_ultralytics()(str(weights))
        self.weights, self.device, self.imgsz = Path(weights), device, imgsz
        # Standard COCO YOLO indices; custom football models should supply a map.
        self.class_map = (
            class_map if class_map is not None else {0: "person", 32: "ball"}
        )

    def detect(self, frames):
        from .auto_pitch import as_numpy

        rows = []
        for f, image in frames:
            prediction = self.model.predict(
                image,
                device=select_device(self.device),
                imgsz=self.imgsz,
                conf=0.15,
                verbose=False,
            )[0]
            boxes = prediction.boxes
            if boxes is None:
                continue
            for box, conf, c in zip(
                as_numpy(boxes.xyxy), as_numpy(boxes.conf), as_numpy(boxes.cls)
            ):
                name = self.class_map.get(int(c))
                if name in ("person", "ball", "referee", "goalkeeper"):
                    rows.append((f, *box, float(conf), name))
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class OpenVinoDetector:
    """RF-DETR models exported to ONNX, run by OpenVINO: about twice as fast on
    a processor as PyTorch, with the same boxes.

    `people` and `ball` may be two files: a detector fine-tuned on players can
    be worse than the stock one on the ball. Export with rfdetr's
    `model.export(shape=(resolution, resolution))`.
    """

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(
        self,
        people: Path,
        ball: Path | None = None,
        people_map: dict[int, str] | None = None,
        ball_map: dict[int, str] | None = None,
        person_conf: float = 0.3,
        ball_conf: float = 0.15,
        overlap: float = 0.7,
        stock_ball: bool = False,
        threads: int = 0,
    ):
        self.people = Path(people)
        self.ball = None if ball is None else Path(ball)
        self.people_map = people_map or {1: "person", 37: "ball"}
        self.ball_map = ball_map or {37: "ball"}
        self.person_conf, self.ball_conf = person_conf, ball_conf
        self.overlap = overlap  # merges two classes given to one person
        self.stock_ball = stock_ball  # ball confidences are those of COCO weights
        self.threads = threads  # 0 uses every core
        self._models = None

    def _load(self):
        if self._models is None:
            try:
                openvino = import_openvino()
            except ImportError as exc:
                raise ImportError("This detector needs: pip install openvino") from exc
            core = openvino.Core()
            # Without this, processes sharing the work all pin to the same cores.
            core.set_property("CPU", {"ENABLE_CPU_PINNING": False})
            if self.threads:
                core.set_property("CPU", {"INFERENCE_NUM_THREADS": self.threads})
            self._models = [
                (core.compile_model(core.read_model(str(path)), "CPU"), classes)
                for path, classes in (
                    (self.people, self.people_map),
                    (self.ball, self.ball_map),
                )
                if path is not None
            ]
        return self._models

    def _run(self, model, image):
        height, width = image.shape[:2]
        size = model.input(0).shape[2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255 - self.MEAN) / self.STD
        out = model(x.transpose(2, 0, 1)[None])
        boxes, logits = out[model.output("dets")][0], out[model.output("labels")][0]
        half = boxes[:, 2:] / 2
        corners = np.concatenate((boxes[:, :2] - half, boxes[:, :2] + half), axis=1)
        return corners * [width, height, width, height], 1 / (1 + np.exp(-logits))

    def detect(self, frames):
        rows = []
        for f, image in frames:
            people = []
            for model, classes in self._load():
                boxes, scores = self._run(model, image)
                for category, name in classes.items():
                    limit = self.ball_conf if name == "ball" else self.person_conf
                    for i in np.flatnonzero(scores[:, category] >= limit):
                        row = (f, *map(float, boxes[i]), float(scores[i, category]), name)
                        (rows if name == "ball" else people).append(row)
            rows.extend(_without_duplicates(people, self.overlap))
        return pd.DataFrame(rows, columns=DET_COLUMNS)


def _without_duplicates(rows, overlap):
    """Keep the most confident of boxes that cover the same person."""
    kept = []
    for row in sorted(rows, key=lambda r: -r[5]):
        x1, y1, x2, y2 = row[1:5]
        for other in kept:
            a1, b1, a2, b2 = other[1:5]
            inter = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
            union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - inter
            if inter > overlap * union:
                break
        else:
            kept.append(row)
    return kept


class FakeDetector:
    def __init__(self, boxes: pd.DataFrame, drop_ball_every: int = 0):
        self.boxes, self.drop_ball_every = boxes.copy(), drop_ball_every

    def detect(self, frames):
        selected = {f for f, _ in frames}
        df = self.boxes.loc[self.boxes.frame.isin(selected)].copy()
        if "cls" not in df:
            df["cls"] = df.role.map(
                {"ball": "ball", "referee": "referee", "goalkeeper": "goalkeeper"}
            ).fillna("person")
        if "confidence" not in df:
            df["confidence"] = 1.0
        if self.drop_ball_every:
            df = df.loc[~(df.cls.eq("ball") & df.frame.mod(self.drop_ball_every).eq(0))]
        return df.reindex(columns=DET_COLUMNS).reset_index(drop=True)
