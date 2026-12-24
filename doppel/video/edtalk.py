"""LOW-END picture: your own clip, with EdTalk (a 270 MB model) redrawing only the mouth to fit the new voice.

Everything else in the frame (you, your clothes, the room, how you move) is your real footage, untouched.
"""

from pathlib import Path

import cv2
import numpy as np

from .. import face, media, models
from ..paths import Stop

FPS = 25  # the speed EdTalk was trained at
RATE, FFT, HOP = 16000, 800, 200


def _mel_bank() -> np.ndarray:
    """80 mel bands from 55 to 7600 Hz (Slaney scale), the hearing EdTalk was trained with."""

    def mel(f):
        f = np.asarray(f, np.float64)
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))

    def hertz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))

    edges = hertz(np.linspace(mel(55), mel(7600), 82))
    bins = np.linspace(0, RATE / 2, FFT // 2 + 1)
    up = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]


def hearing(x: np.ndarray, count: int) -> np.ndarray:
    """For each video frame, the 0.2 seconds of sound around it as an 80 x 16 picture."""
    x = np.append(x[:1], x[1:] - 0.97 * x[:-1])
    x = np.pad(x, FFT // 2)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)
    slices = np.lib.stride_tricks.sliding_window_view(x, FFT)[::HOP]
    loud = np.abs(np.fft.rfft(slices * window, axis=1)) @ _mel_bank().T
    mel = np.clip(8 * (20 * np.log10(np.maximum(1e-5, loud)) + 80) / 100 - 4, -4, 4).astype(np.float32)
    at = np.array([[int(80 * (i - 2) / FPS) + k for k in range(16)] for i in range(count)])
    return mel[np.clip(at, 0, len(mel) - 1)].transpose(0, 2, 1)[:, None]


def _mouth_mask() -> np.ndarray:
    """Soft patch over the mouth and chin inside the 512 px face square; 1 = redrawn, 0 = your real footage."""
    y, x = np.mgrid[0:512, 0:512].astype(np.float32)
    wide = np.interp(y, [300, 350, 430, 512], [84, 122, 122, 92])
    side = np.clip((wide - np.abs(x - 256)) / 44, 0, 1)
    top, bottom = np.clip((y - 320) / 30, 0, 1), np.clip((496 - y) / 40, 0, 1)
    m = side * top * bottom
    return cv2.GaussianBlur(m * m * (3 - 2 * m), (0, 0), 7)[..., None]


def _steady(points: np.ndarray) -> np.ndarray:
    """Take the jitter out of the tracked points without lagging behind real movement."""
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.6) ** 2)
    padded = np.pad(points, ((4, 4), (0, 0), (0, 0)), mode="edge")
    return np.stack(
        [(padded[i : i + 9] * kernel[:, None, None]).sum(0) / kernel.sum() for i in range(len(points))]
    ).astype(np.float32)


def _order(first: int, last: int, count: int) -> list:
    """Which clip frame to show at each moment: forward, then backward, then forward again, so it never jumps."""
    there = list(range(first, last + 1))
    loop = there + there[-2:0:-1] if len(there) > 2 else there
    return [loop[i % len(loop)] for i in range(count)]


def track(clip, folder: Path) -> tuple:
    """Save the clip's frames as pictures and follow the face through them."""
    folder.mkdir(parents=True, exist_ok=True)
    points, size = [], media.info(clip)
    for i, frame in enumerate(media.frames(clip, size.width, size.height, FPS)):
        media.save_picture(folder / f"{i:05}.jpg", frame)
        faces = face.find(frame)
        points.append(faces[0][1] if faces else None)
    seen = [i for i, p in enumerate(points) if p is not None]
    # the longest stretch where the face never disappears for more than 5 frames
    runs, start = [], 0
    for k in range(1, len(seen) + 1):
        if k == len(seen) or seen[k] - seen[k - 1] > 6:
            runs.append((seen[start], seen[k - 1]))
            start = k
    if not runs or max(b - a for a, b in runs) < FPS:
        raise Stop(
            "I can't follow your face through the clip.",
            "Record again facing the camera, with your whole face visible the whole time.",
        )
    a, b = max(runs, key=lambda r: r[1] - r[0])
    known = [i for i in seen if a <= i <= b]
    flat = np.array([points[i] for i in known]).reshape(len(known), -1)
    full = np.stack([np.interp(np.arange(a, b + 1), known, flat[:, c]) for c in range(10)], 1).reshape(-1, 5, 2)
    return a, b, _steady(full)


def make(clip, voice, out, workdir: Path, tell, strength: float = 0.6) -> Path:
    tell("Following your face", 0.0)
    a, b, points = track(clip, workdir / "frames")
    model = face.session(models.need("edtalk"))
    x = media.sound(voice, RATE)
    count = int(np.ceil(len(x) / RATE * FPS))
    ears, order, mask = hearing(x, count), _order(a, b, count), _mouth_mask()
    size = media.info(clip)
    weight = np.array([strength], np.float32)
    with media.Writer(out, size.width, size.height, FPS, quality=14) as film:
        for i, at in enumerate(order):
            frame = media.load_picture(workdir / "frames" / f"{at:05}.jpg")
            film.add(redraw(model, frame, points[at - a], ears[i], weight, mask))
            if i % 5 == 0:
                tell(f"Matching your lips to the voice: {i / FPS:.0f} of {count / FPS:.0f} seconds", i / count)
    return Path(out)


def redraw(
    model, frame: np.ndarray, points: np.ndarray, sound: np.ndarray, weight: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """One frame (RGB) with a new mouth."""
    h, w = frame.shape[:2]
    move = face.to_square(points)
    square = cv2.warpAffine(
        frame,
        move,
        (512, 512),
        flags=cv2.INTER_AREA if move[0, 0] < 1 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    small = cv2.resize(square, (256, 256), interpolation=cv2.INTER_AREA)
    drawn = model.run(
        None,
        {"source": sound[None], "target": (small.transpose(2, 0, 1)[None] / 255).astype(np.float32), "weight": weight},
    )[0][0]
    drawn = cv2.resize(
        (np.clip(drawn, 0, 1).transpose(1, 2, 0) * 255).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC
    )
    real = square.astype(np.float32)
    seen = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )  # the real face, as soft as the model saw it
    # same light as the real footage: compare the two on the ring of skin around the patch
    ring = ((mask > 0.05) & (mask < 0.5)).astype(np.float32)
    drawn += (ring * (seen - drawn)).sum((0, 1)) / ring.sum()
    # Where the model left the face alone (cheeks, chin), put your real skin detail back. Only the new mouth stays soft.
    change = cv2.GaussianBlur(np.abs(drawn - seen).mean(2), (0, 0), 5)
    same = np.clip(1.35 - change / 14, 0, 1)[..., None]
    drawn += (real - seen) * same
    drawn += (1 - same) * 0.35 * (drawn - cv2.GaussianBlur(drawn, (0, 0), 2.2))  # and give the mouth a little crispness
    mixed = real * (1 - mask) + drawn * mask
    back = cv2.invertAffineTransform(move)
    x0, y0, x1, y1 = _bounds(back, w, h)
    back[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    patch = cv2.warpAffine(mixed, back, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(np.clip(mask * 1.6, 0, 1), back, size, flags=cv2.INTER_LINEAR)[..., None]
    under = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(under + (patch - under) * alpha, 0, 255).astype(np.uint8)
    return frame


def _bounds(back: np.ndarray, w: int, h: int) -> tuple:
    corners = cv2.transform(np.array([[[0, 0], [512, 0], [0, 512], [512, 512]]], np.float32), back)[0]
    (x0, y0), (x1, y1) = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)
