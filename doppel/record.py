"""Step 3: the cloned voice says each line, Whisper listens back, and bad takes are done again.

This is the "it checked its own work" part of the video. The most common fault of voice clones is the last
two or three words coming out swallowed or garbled, so the end of every line gets its own check.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import listen, media, words

RATE = 24000
TRIES = 6
GAP = 0.30  # seconds between lines


@dataclass
class Take:
    sound: np.ndarray
    times: list
    faults: int
    wrong: list
    extra: list
    heard: str
    match: float
    number: int = 1


@dataclass
class Voice:
    file: Path
    seconds: float
    lines: list  # words.Line
    starts: list  # when each line starts
    ends: list
    times: list  # per line, (start, end) of each spoken word
    takes: list  # Take used for each line
    parts: list = field(default_factory=list)  # one wav per line, for LTX

    def report(self) -> dict:
        return {
            "lines": [
                {
                    "text": " ".join(line.show),
                    "spoken as": line.text,
                    "heard": t.heard,
                    "takes": t.number,
                    "not sure about": t.wrong + t.extra,
                    "voice match": round(t.match, 2),
                }
                for line, t in zip(self.lines, self.takes)
            ],
            "words": sum(len(line.owner) for line in self.lines),
            "words not confirmed": sum(len(t.wrong) for t in self.takes),
            "retakes": sum(t.number - 1 for t in self.takes),
        }


def _take(engine, text: str, file: Path, number: int, code: str, you: np.ndarray) -> Take:
    engine.speak(text, file, number)
    x = media.sound(file, RATE)
    a, b = listen.speech_edges(x, RATE)
    x = x[int(a * RATE) : int(b * RATE)]
    if len(x) < RATE // 5:
        return Take(np.zeros(RATE // 5, np.float32), [], 99, ["silence"], [], "", 0.0, number + 1)
    loud = np.sqrt(np.mean(x[np.abs(x) > np.abs(x).max() * 0.05] ** 2) + 1e-9)
    x = x * min(0.12 / loud, 0.95 / np.abs(x).max())
    fade = np.minimum(1, np.minimum(np.arange(len(x)) / 120, np.arange(len(x))[::-1] / 480))
    x = (x * fade).astype(np.float32)
    media.save_wav(file, x, RATE)
    low = media.sound(file)
    c = words.compare(text, listen.words(low, code))
    return Take(x, c.times, c.faults, c.wrong, c.extra, c.heard, listen.match(listen.voiceprint(low), you), number + 1)


def record(lines: list, engine, you: np.ndarray, folder: Path, code: str, tell, tries: int = TRIES) -> Voice:
    folder.mkdir(parents=True, exist_ok=True)
    used = []
    for n, line in enumerate(lines):
        best = None
        for k in range(tries):
            tell(
                f"Line {n + 1} of {len(lines)}"
                + (
                    f', take {k + 1}: "{", ".join((best.wrong + best.extra)[:3]) or "the ending"}" wasn\'t clear'
                    if k
                    else ""
                ),
                (n + k / tries) / len(lines),
            )
            t = _take(engine, line.text, folder / f"line-{n + 1:02}-take-{k + 1}.wav", k, code, you)
            if best is None or (t.faults, -t.match) < (best.faults, -best.match):
                best = t
            if best.faults == 0:
                break
        best.number = k + 1
        used.append(best)

    pieces, starts, ends, times, parts, at = [np.zeros(int(0.25 * RATE), np.float32)], [], [], [], [], 0.25
    for n, t in enumerate(used):
        starts.append(at)
        ends.append(at + len(t.sound) / RATE)
        times.append([(at + a, at + b) for a, b in t.times] or [(at, ends[-1])] * len(lines[n].owner))
        gap = np.zeros(int((GAP if n < len(used) - 1 else 0.6) * RATE), np.float32)
        pieces += [t.sound, gap]
        parts.append(media.save_wav(folder / f"line-{n + 1:02}.wav", t.sound, RATE))
        at = ends[-1] + len(gap) / RATE
    whole = np.concatenate(pieces)
    return Voice(
        media.save_wav(folder / "voice.wav", whole, RATE), len(whole) / RATE, lines, starts, ends, times, used, parts
    )
