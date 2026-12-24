"""Finding the face, and making sure the picture is something this app should touch."""

from functools import lru_cache

import cv2
import numpy as np

from . import models


def session(path):
    """An ONNX model on the graphics card when there is one, otherwise on the processor."""
    import onnxruntime as ort

    fast = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in ort.get_available_providers()]
    for providers in (
        ([*fast, "CPUExecutionProvider"], ["CPUExecutionProvider"]) if fast else (["CPUExecutionProvider"],)
    ):
        try:
            made = ort.InferenceSession(str(path), providers=providers)
            made.run(
                None,
                {
                    i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
                    for i in made.get_inputs()
                },
            )
            return made
        except Exception:  # noqa: BLE001 - some cards can't run some models; the processor always can
            continue
    raise RuntimeError(f"{path} can't be opened")


@lru_cache(maxsize=1)
def _finder():
    return session(models.need("face"))


def find(rgb: np.ndarray, sure: float = 0.6) -> list:
    """Faces in a picture, biggest first: [(x, y, w, h), five points], where the points are eyes, nose and mouth corners."""
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    board = np.zeros((640, 640, 3), np.uint8)
    board[: small.shape[0], : small.shape[1]] = small
    out = _finder().run(
        None, {_finder().get_inputs()[0].name: board[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)}
    )
    boxes, points, scores = [], [], []
    for k, step in enumerate((8, 16, 32)):
        side = 640 // step
        score = np.sqrt(np.clip(out[k][0, :, 0], 0, 1) * np.clip(out[k + 3][0, :, 0], 0, 1))
        at = np.flatnonzero(score >= sure)
        grid = np.stack([at % side, at // side], 1).astype(np.float32)
        box, pts = out[k + 6][0, at], out[k + 9][0, at]
        centre, size = (grid + box[:, :2]) * step, np.exp(box[:, 2:]) * step
        boxes += np.concatenate([centre - size / 2, size], 1).tolist()
        points += ((pts.reshape(-1, 5, 2) + grid[:, None]) * step).tolist()
        scores += score[at].tolist()
    keep = cv2.dnn.NMSBoxes(boxes, scores, sure, 0.3) if boxes else []
    faces = [(np.array(boxes[i]) / scale, np.array(points[i], np.float32) / scale) for i in np.array(keep).reshape(-1)]
    return sorted(faces, key=lambda f: -f[0][2] * f[0][3])


def turned(points: np.ndarray) -> float:
    """0 when facing the camera, towards 1 when looking sideways."""
    left, right, nose = points[0], points[1], points[2]
    along = np.dot(nose - left, right - left) / (np.linalg.norm(right - left) ** 2 + 1e-6)
    return float(min(1, abs(along - 0.5) * 2))


# The five points of a straight-on face in a 512 px square (the layout most face models are trained on).
SQUARE = np.array(
    [[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]], np.float32
)


def to_square(points: np.ndarray) -> np.ndarray:
    """The move (shift, turn, zoom) that puts a face into the 512 px square."""
    return cv2.estimateAffinePartial2D(np.asarray(points, np.float32), SQUARE, method=cv2.LMEDS)[0]


@lru_cache(maxsize=1)
def _guard():
    return session(models.need("safety"))


def undressed(rgb: np.ndarray) -> float:
    """How sure the safety model is that a picture shows nudity (0 to 1)."""
    x = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    a, b = _guard().run(None, {_guard().get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    return float(np.exp(a) / (np.exp(a) + np.exp(b)))
