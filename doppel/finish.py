"""Step 5: the finished 9:16 video. Word-by-word captions, an "AI clone" tag, small zooms on each line, even loudness."""

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import face, media
from .paths import FONTS, Stop

W, H, FPS = 1080, 1920, 25
INK, PAPER, SUN = (18, 20, 24), (255, 255, 255), (255, 201, 60)
CAPTION_Y, SPLIT_Y, LEFT, RIGHT = 1330, 960, 70, 950  # inside the area Instagram and YouTube leave free of buttons
TAG = "AI clone"  # always shown: the LTX licence asks for it, and so do Instagram and YouTube


@lru_cache
def font(size: int, name: str = "ExtraBold") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Archivo-{name}.ttf"), size)


def cards(voice) -> list:
    """Captions of one to four words: [(start, end, [(word, start, end), ...])]."""
    out = []
    for line, times in zip(voice.lines, voice.times):
        words = []
        for i, token in enumerate(line.show):
            mine = [t for t, owner in zip(times, line.owner) if owner == i]
            if mine:
                words.append((token, mine[0][0], mine[-1][1]))
            elif words:  # a lone dash or symbol rides along with the word before it
                words[-1] = (f"{words[-1][0]} {token}", *words[-1][1:])
        group = []
        for word in words:
            size = sum(len(w[0]) + 1 for w in group) + len(word[0])
            if group and (len(group) == 4 or size > 20 or re.search(r"[.!?,;:]$", group[-1][0])):
                out.append(group)
                group = []
            group.append(word)
        if group:
            out.append(group)
    done = []
    for i, group in enumerate(out):
        start, end = group[0][1] - 0.04, group[-1][2] + 0.3
        if i + 1 < len(out):
            end = min(end, out[i + 1][0][1] - 0.04)
        done.append((start, max(end, start + 0.12), group))
    return done


def _text(words: list, active: int, size: int = 88) -> np.ndarray:
    """One caption as an RGBA picture, with the word being said in yellow."""
    while True:
        f = font(size)
        gap, rows, row, width = f.getlength(" "), [], [], 0
        for i, word in enumerate(words):
            w = f.getlength(word)
            if row and width + gap + w > RIGHT - LEFT:
                rows.append((row, width))
                row, width = [], 0
            width += (gap if row else 0) + w
            row.append((i, word, w))
        rows.append((row, width))
        if max(w for _, w in rows) <= RIGHT - LEFT or size < 40:
            break
        size -= 6
    high = round(size * 1.12)
    image = Image.new("RGBA", (RIGHT - LEFT + 80, high * len(rows) + 80), (*INK, 0))
    glow, draw = Image.new("L", image.size, 0), ImageDraw.Draw(image)
    dark = ImageDraw.Draw(glow)
    spots = []
    for r, (row, width) in enumerate(rows):
        x = (image.width - width) / 2
        for i, word, w in row:
            spots.append((x, 40 + r * high, word, SUN if i == active else PAPER))
            x += w + gap
    for x, y, word, _ in spots:
        dark.text((x, y + 5), word, font=f, fill=255, stroke_width=9, stroke_fill=255)
    image.putalpha(glow.filter(ImageFilter.GaussianBlur(9)).point(lambda v: min(255, int(v * 0.8))))
    for x, y, word, colour in spots:
        draw.text((x, y), word, font=f, fill=(*colour, 255), stroke_width=5, stroke_fill=(*INK, 255))
    return np.array(image)


def _pill(text: str, back: tuple, ink: tuple, size: int = 38) -> np.ndarray:
    f = font(size, "SemiBold")
    w, h = round(f.getlength(text)) + 48, size + 30
    big = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), radius=h * 2, fill=255)
    image = Image.new("RGBA", (w, h), (*back, 0))
    image.putalpha(big.resize((w, h), Image.LANCZOS))
    ImageDraw.Draw(image).text((w / 2, h / 2 - 1), text, font=f, fill=(*ink, 255), anchor="mm")
    return np.array(image)


def _title(text: str) -> np.ndarray:
    words, size = text.split(), 118
    while True:
        f, rows = font(size), [[]]
        for word in words:
            if rows[-1] and f.getlength(" ".join([*rows[-1], word])) > RIGHT - LEFT:
                rows.append([])
            rows[-1].append(word)
        if (len(rows) <= 3 and max(f.getlength(" ".join(r)) for r in rows) <= RIGHT - LEFT) or size < 50:
            break
        size -= 6
    high = round(size * 1.02)
    image = Image.new("RGBA", (W, high * len(rows) + 60), (*INK, 0))
    draw = ImageDraw.Draw(image)
    for r, row in enumerate(rows):
        draw.text(
            ((LEFT + RIGHT) / 2, 20 + r * high),
            " ".join(row),
            font=f,
            fill=(*PAPER, 255),
            stroke_width=7,
            stroke_fill=(*INK, 255),
            anchor="ma",
        )
    return np.array(image)


def paste(frame: np.ndarray, picture: np.ndarray, x: int, y: int, strength: float = 1.0) -> None:
    """Lay an RGBA picture on an RGB frame, in place."""
    h, w = picture.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x0 >= x1 or y0 >= y1:
        return
    top = picture[y0 - y : y1 - y, x0 - x : x1 - x]
    a = top[..., 3:].astype(np.float32) * (strength / 255)
    under = frame[y0:y1, x0:x1]
    under[:] = (under + (top[..., :3] - under.astype(np.float32)) * a).astype(np.uint8)


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def _view(frame: np.ndarray, centre: tuple, zoom: float, w: int, h: int, aim: float = 0.42) -> np.ndarray:
    """A w x h cut of the frame around the face, zoomed."""
    scale = max(w / frame.shape[1], h / frame.shape[0]) * zoom
    x = np.clip(centre[0] * scale - w / 2, 0, frame.shape[1] * scale - w)
    y = np.clip(centre[1] * scale - h * aim, 0, frame.shape[0] * scale - h)
    if abs(scale - 1) < 1e-6 and not x and not y:
        return frame.copy()
    return cv2.warpAffine(
        frame,
        np.array([[scale, 0, -x], [0, scale, -y]], np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _face(video) -> tuple:
    """Where the face sits in the finished picture: (centre x, centre y, top, chin)."""
    spots = [face.find(f)[:1] for f in media.frames(video, W, H, 1, seconds=8)]
    boxes = [s[0][0] for s in spots if s]
    if not boxes:
        return W / 2, H * 0.42, H * 0.28, H * 0.56
    x, y, w, h = np.median(boxes, 0)
    return x + w / 2, y + h / 2, y - h * 0.12, y + h * 1.04


def finish(
    picture, voice, you, out, title: str = "", captions: bool = True, compare: bool = False, tell=lambda *_: None
) -> Path:
    """Draw the final video. With compare=True the second line is shown next to the real clip, like in the reel."""
    out = Path(out)
    shown = cards(voice) if captions else []
    made = {}
    tag, real = _pill(TAG, SUN, INK), _pill("Original clip", PAPER, INK)
    head = _title(title) if title.strip() else None
    *middle, brow, chin = _face(picture)
    n = min(1, len(voice.lines) - 1)
    split = (
        (voice.starts[n] - 0.1, (voice.starts[n + 1] if n + 1 < len(voice.starts) else voice.ends[n]) - 0.1)
        if compare
        else (9e9, 9e9)
    )
    head_end = min(2.8, split[0])
    head_y, low = 340, False
    if head is not None and head_y + head.shape[0] > brow:  # no room above the face: put the title under the chin
        low, head_y = True, int(min(max(chin + 30, 1080), 1380 - head.shape[0]))
    beside = media.frames(you.video, W, H, FPS) if compare else None
    total = int(round(voice.seconds * FPS))
    silent = out.with_name(out.stem + "-silent.mp4")
    last = None
    with media.Writer(silent, W, H, FPS) as film:
        source = media.frames(picture, W, H, FPS)
        for i in range(total):
            t = i / FPS
            frame = next(source, last)
            if frame is None:
                raise Stop(
                    "The picture step made an empty video.",
                    "Try again. If it keeps happening, open an issue with the report file.",
                )
            last = frame
            line = max([k for k, s in enumerate(voice.starts) if t >= s - 0.1], default=0)
            into = t - max(0, voice.starts[line] - 0.1)
            zoom = (1.0, 1.075)[line % 2] + 0.018 * min(1, into / 4)  # a small jump on each line, then a slow push in
            if split[0] <= t < split[1]:
                view = np.empty((H, W, 3), np.uint8)
                view[SPLIT_Y:] = _view(frame, middle, 1.0, W, H - SPLIT_Y, 0.46)
                other = next(beside, None)
                if other is not None:
                    view[:SPLIT_Y] = _view(other, middle, 1.0, W, SPLIT_Y, 0.5)
                slide = ease((t - split[0]) / 0.28)
                if slide < 1:
                    whole = _view(frame, middle, zoom, W, H)
                    edge = int(round(SPLIT_Y * slide))
                    moved = whole.copy()
                    moved[:edge] = view[SPLIT_Y - edge : SPLIT_Y]
                    view = moved
                else:
                    view[SPLIT_Y - 3 : SPLIT_Y + 3] = PAPER
                    paste(view, real, 48, 250)
                paste(view, tag, 48, SPLIT_Y + 120 if slide >= 1 else 250)
                caption_y = round(
                    CAPTION_Y + (SPLIT_Y - CAPTION_Y) * slide
                )  # on the line between the two, clear of both mouths
            else:
                view = _view(frame, middle, zoom, W, H)
                paste(view, tag, 48, 250)
                caption_y = CAPTION_Y
            if head is not None and t < head_end:
                paste(view, head, 0, head_y, ease(t / 0.2) * ease((head_end - t) / 0.2))
                caption_y = max(caption_y, 1455) if low else caption_y
            for k, (start, end, group) in enumerate(shown):
                if start <= t < end:
                    active = max([j for j, w in enumerate(group) if t >= w[1] - 0.04], default=0)
                    if (k, active) not in made:
                        made[k, active] = _text([w[0] for w in group], active)
                    card = made[k, active]
                    paste(
                        view,
                        card,
                        (LEFT + RIGHT - card.shape[1]) // 2,
                        caption_y - card.shape[0] // 2 + round(14 * (1 - ease((t - start) / 0.12))),
                        ease((t - start) / 0.08 + 0.35),
                    )
                    break
            film.add(view)
            if i % 10 == 0:
                tell("Adding captions", i / total)
    _join(silent, voice.file, out)
    silent.unlink()
    return out


def _join(picture, voice, out) -> None:
    """Put the clean voice on the picture at -14 LUFS, the level Instagram and YouTube play at.

    The voice file is used as it is. It never goes through the video model, which is one place where a clone
    can pick up a robotic sound.
    """
    aim = "loudnorm=I=-14:TP=-1.2:LRA=9"
    text = subprocess.run(
        [media.ffmpeg(), "-hide_banner", "-i", str(voice), "-af", aim + ":print_format=json", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr
    m = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
    aim += f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
    media.run(
        "-i",
        picture,
        "-i",
        voice,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-af",
        f"{aim},aresample=48000,apad",
        "-shortest",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ac",
        2,
        "-metadata",
        "title=AI clone",
        "-metadata",
        "comment=This person did not record this. Made with AI (doppel).",
        "-movflags",
        "+faststart",
        out,
    )
