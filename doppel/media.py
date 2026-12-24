"""Reading and writing video and sound with ffmpeg."""

import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .paths import Stop


@lru_cache
def ffmpeg() -> str:
    """The ffmpeg on this computer, or the copy that comes with the imageio-ffmpeg package."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run(*args) -> None:
    done = subprocess.run(
        [ffmpeg(), "-y", "-v", "error", *map(str, args)], capture_output=True, text=True, errors="replace"
    )
    if done.returncode:
        raise Stop("The video tool (ffmpeg) stopped.", (done.stderr.strip().splitlines() or ["No details."])[-1])


@dataclass
class Info:
    width: int
    height: int
    fps: float
    seconds: float
    has_picture: bool
    has_sound: bool
    hdr: bool = False


# iPhones and newer Androids film in HDR. Without this the picture comes out grey and washed out.
FROM_HDR = "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"


def info(path) -> Info:
    """Size (after any phone rotation), frame rate and length of a file."""
    text = subprocess.run(
        [ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace"
    ).stderr
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    seconds = int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) if length else 0.0
    video = next(
        (line for line in text.splitlines() if re.search(r"Stream #.*Video:", line) and "attached pic" not in line), ""
    )
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})", video)
    fps = re.search(r"([\d.]+) fps", video)
    w, h = (int(size[1]), int(size[2])) if size else (0, 0)
    turn = re.search(r"rotation of (-?[\d.]+)", text)
    if turn and round(abs(float(turn[1]))) % 180 == 90:
        w, h = h, w
    return Info(
        w,
        h,
        float(fps[1]) if fps else 0.0,
        seconds,
        bool(size),
        bool(re.search(r"Stream #.*Audio:", text)),
        bool(re.search(r"arib-std-b67|smpte2084", video)),
    )


def sound(path, rate: int = 16000) -> np.ndarray:
    """Any audio or video file as mono float samples."""
    done = subprocess.run(
        [ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True,
    )
    return np.frombuffer(done.stdout, np.float32).copy()


def save_wav(path, x: np.ndarray, rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def frames(path, width: int, height: int, fps: float, filters: str = "", start: float = 0, seconds: float = 0):
    """Yield RGB frames of exactly width x height."""
    vf = ",".join(p for p in (filters, f"fps={fps}", f"scale={width}:{height}:flags=lanczos", "setsar=1") if p)
    cut = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{seconds:.3f}"] if seconds else [])
    pipe = subprocess.Popen(
        [ffmpeg(), "-v", "error", *cut, "-i", str(path), "-an", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    size = width * height * 3
    try:
        while len(raw := pipe.stdout.read(size)) == size:
            yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    finally:
        pipe.stdout.close()
        pipe.kill()
        pipe.wait()


class Writer:
    """Write RGB frames to an H.264 file: with Writer(...) as w: w.add(frame)."""

    def __init__(self, path, width: int, height: int, fps: float, quality: int = 17):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pipe = subprocess.Popen(
            [
                ffmpeg(),
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(quality),
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def add(self, frame: np.ndarray) -> None:
        self.pipe.stdin.write(np.ascontiguousarray(frame, np.uint8).data)

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.pipe.stdin.close()
        error = self.pipe.stderr.read().decode(errors="replace").strip()
        if self.pipe.wait() and not kind:
            raise Stop("Couldn't write the video.", error.splitlines()[-1] if error else "Is the disk full?")


def save_picture(path, rgb: np.ndarray, quality: int = 96) -> Path:
    """OpenCV can't open files in folders with non-English names on Windows, so the reading and writing is done here."""
    path = Path(path)
    data = cv2.imencode(
        path.suffix, rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else []
    )[1]
    path.write_bytes(data.tobytes())
    return path


def load_picture(path) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def loudness(path) -> float:
    """Integrated loudness in LUFS."""
    text = subprocess.run(
        [ffmpeg(), "-hide_banner", "-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", text)
    return float(found[-1]) if found else -70.0
