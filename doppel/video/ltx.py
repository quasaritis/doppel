"""EXACT picture: LTX 2.3 turns a still from your clip plus the cloned voice into a talking video.

LTX makes a few seconds at a time, so every line of the script is its own shot. Each shot starts from a real
picture of you and is driven by the sound of that line.

What LTX is asked to do is fixed below and is not a setting. It can only show the person from the clip, in the
same clothes and the same place, talking to the camera. That is on purpose: a tool that puts a real person
into any scene someone types is a different, and dangerous, thing.
"""

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import face, media
from ..paths import Stop

FPS = 25
PROMPT = (
    "A person talks directly to the camera in a casual phone video, saying every word of the audio with accurate, natural lip movement. "
    "Relaxed blinking, small natural head movements, eyes on the camera. The same person, the same clothes, the same background and the same light "
    "as in the first frame, from start to end. The framing stays the same. {camera} {energy}"
)
CAMERA = {"handheld": "The phone is held in one hand and moves very slightly.", "still": "The camera does not move."}
ENERGY = {
    "calm": "The person is calm and speaks quietly.",
    "natural": "The person speaks in a normal, friendly way.",
    "lively": "The person is lively and expressive.",
}


@dataclass
class Shot:
    number: int
    still: Path
    sound: Path
    frames: int  # what is needed
    length: int  # what LTX is asked for: always 8 x n + 1
    seed: int
    out: Path
    fault: str = ""  # what was still wrong with it after the last take


def prompt(camera: str = "handheld", energy: str = "natural") -> str:
    return PROMPT.format(camera=CAMERA[camera], energy=ENERGY[energy])


def plan(voice, stills: list, folder: Path) -> list:
    """One shot per line. Shots meet in the pause just before a line starts, and together they cover the whole voice."""
    folder.mkdir(parents=True, exist_ok=True)
    edges = [0.0, *[s - 0.12 for s in voice.starts[1:]], voice.seconds]
    marks = [round(e * FPS) for e in edges]
    x, shots, seed = media.sound(voice.file, 48000), [], random.randrange(10**6)  # a new try gives new shots
    for n in range(len(voice.lines)):
        count = marks[n + 1] - marks[n]
        length = -(-(count + 3 - 1) // 8) * 8 + 1  # a little longer than the speech, so the last word is never cut
        piece = np.zeros(round(length / FPS * 48000), np.float32)
        part = x[round(marks[n] / FPS * 48000) : round(marks[n + 1] / FPS * 48000)]
        piece[: len(part)] = part
        shots.append(
            Shot(
                n + 1,
                stills[n % len(stills)],
                media.save_wav(folder / f"shot-{n + 1:02}.wav", piece, 48000),
                count,
                length,
                seed + n,
                folder / f"shot-{n + 1:02}.mp4",
            )
        )
    return shots


def look(path: Path) -> str:
    """Watch a finished shot. Returns what is wrong with it, or "" when it is fine."""
    seen, total, bare, mouths, noses = 0, 0, 0, [], []
    for k, picture in enumerate(media.frames(path, 540, 960, 12.5)):
        total += 1
        faces = face.find(picture)
        if faces:
            seen += 1
            square = cv2.warpAffine(picture, face.to_square(faces[0][1]), (512, 512))
            square = cv2.GaussianBlur(cv2.cvtColor(square, cv2.COLOR_RGB2GRAY), (0, 0), 3).astype(np.float32)
            mouths.append(square[335:425, 195:317])
            noses.append(square[215:305, 195:317])
        if k % 12 == 0:
            bare += face.undressed(picture) > 0.6
    if not total:
        return "it came out empty"
    if bare:
        return "the safety check refused it"
    if seen < total * 0.8:
        return "the face got lost"
    # LTX sometimes gives back the photo with a slow zoom. Then the mouth moves no more than the nose does.
    # Measured: talking 9 to 11 and 2.8 times the nose. A photo that zooms or shakes: under 3.5 and 1.7 times.
    mouth, nose = moving(mouths), moving(noses)
    return "the mouth hardly moves" if mouth < 1 or mouth < 5 and mouth < 2.1 * nose else ""


def moving(parts: list) -> float:
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(parts, parts[1:])])) if len(parts) > 1 else 0.0


def make(kind: str, shots: list, words: str, out: Path, tell, tries: int = 3) -> Path:
    from . import ltx_comfy, ltx_mac

    with ltx_mac.Mac() if kind == "mac" else ltx_comfy.Comfy(tell) as engine:
        for n, shot in enumerate(shots):
            for k in range(tries):
                again = f", take {k + 1}: {shot.fault}" if k else ""
                tell(f"LTX 2.3 is filming shot {n + 1} of {len(shots)}{again}", n / len(shots))
                engine.film(shot, words)
                shot.fault = look(shot.out)
                if not shot.fault:
                    break
                shot.seed += 1000
            if "safety" in shot.fault or "empty" in shot.fault:
                raise Stop(f"Shot {n + 1} didn't work: {shot.fault}.", "Try again with a different clip.")
    return join(shots, out)


def join(shots: list, out: Path) -> Path:
    size = media.info(shots[0].out)
    with media.Writer(out, size.width, size.height, FPS, quality=13) as film:
        for shot in shots:
            last, done = None, 0
            for last in media.frames(shot.out, size.width, size.height, FPS):
                if done == shot.frames:
                    break
                film.add(last)
                done += 1
            for _ in range(shot.frames - done):  # hold the last picture if a shot came out short
                film.add(last)
    return out
