"""Step 1: look at the uploaded video, say plainly what is good or bad about it, and get it ready."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import face, listen, media, words
from .paths import Stop

GOOD, CARE, BAD = "good", "care", "bad"
SIZE = (1080, 1920)


@dataclass
class Report:
    notes: list = field(default_factory=list)  # (GOOD | CARE | BAD, what, what to do)
    words: list = field(default_factory=list)
    box: tuple = ()  # where to crop, in the original picture

    def add(self, level: str, what: str, fix: str = "") -> None:
        self.notes.append((level, what, fix))

    @property
    def usable(self) -> bool:
        return all(level != BAD for level, _, _ in self.notes)


def _decibels(x: np.ndarray) -> np.ndarray:
    hop = listen.RATE // 20
    n = len(x) // hop
    return 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6) if n else np.array([-120.0])


def inspect(path, language: str = "en") -> Report:
    """Everything that decides whether the clone will look and sound like the person."""
    r = Report()
    about = media.info(path)
    if not about.has_picture:
        r.add(BAD, "This file has no picture.", "Upload a video, not a sound file.")
        return r
    if not about.has_sound:
        r.add(
            BAD, "This video has no sound.", "Record again with the microphone on. The voice is copied from this clip."
        )
        return r

    # length
    if about.seconds < 5:
        r.add(
            BAD, f"The clip is only {about.seconds:.0f} seconds long.", "Record 15 to 30 seconds of yourself talking."
        )
    elif about.seconds < 10:
        r.add(
            CARE,
            f"The clip is {about.seconds:.0f} seconds long.",
            "It can work, but 15 to 30 seconds copies your voice better.",
        )
    else:
        r.add(
            GOOD,
            f"Length: {about.seconds:.0f} seconds."
            + (" Only the first 60 seconds are used." if about.seconds > 60 else ""),
        )
    if min(about.width, about.height) < 480:
        r.add(
            CARE,
            f"Low picture quality ({about.width} x {about.height}).",
            "Send the original file from your phone. WhatsApp shrinks videos.",
        )

    # voice
    x = media.sound(path)[: 60 * listen.RATE]
    level = _decibels(x)
    voice, noise = np.percentile(level, 90), np.percentile(level, 8)
    r.words = listen.words(x, language)
    if len(r.words) < 8:
        r.add(
            BAD,
            "I can't hear enough talking in this clip.",
            "Talk normally for 15 to 30 seconds, close to the phone, in a quiet room.",
        )
    elif voice < -42:
        r.add(CARE, "Your voice is very quiet.", "Hold the phone closer and record again if the clone sounds weak.")
    elif voice - noise < 14:
        r.add(
            CARE,
            "There is a lot of background noise or music.",
            "The clone copies the noise too. A quiet room gives a much cleaner voice.",
        )
    else:
        r.add(GOOD, f"Voice: clear, {len(r.words)} words heard.")
    if (np.abs(x) > 0.985).mean() > 0.002:
        r.add(CARE, "The sound is too loud and crackles in places.", "Move a little away from the microphone.")

    # face
    seen, many, angles, wide, centres, bare = 0, 0, [], [], [], []
    shots = 12
    small = 720 / max(about.width, about.height)
    w, h = round(about.width * small / 2) * 2, round(about.height * small / 2) * 2
    used = min(about.seconds, 60)
    pictures = list(media.frames(path, w, h, shots / max(used, 1), seconds=used))
    for picture in pictures:
        faces = face.find(picture)
        bare.append(face.undressed(picture))
        if faces:
            (fx, fy, fw, fh), points = faces[0]
            seen += 1
            many += len(faces) > 1 and faces[1][0][2] > fw * 0.5
            angles.append(face.turned(points))
            wide.append(fw)
            centres.append((fx + fw / 2, fy + fh / 2))
    total = max(1, len(pictures))
    if sum(b > 0.6 for b in bare) >= 2:
        r.add(
            BAD,
            "This clip looks like it shows nudity, so I won't use it.",
            "Use a clip where the person is fully dressed.",
        )
        return r
    if seen < total * 0.5:
        r.add(
            BAD,
            "I can't find a face in most of this clip.",
            "Face the camera in good light, with nothing covering your face.",
        )
        return r
    if many > total * 0.3:
        r.add(BAD, "There is more than one person in this clip.", "Record a clip with only you in it.")
    cx, cy = np.median(centres, 0) / small
    r.box = _crop(about.width, about.height, cx, cy)
    share = np.median(wide) / small / r.box[2]
    if np.median(angles) > 0.55:
        r.add(
            CARE,
            "You are looking to the side most of the time.",
            "Look into the camera. The mouth only comes out well from the front.",
        )
    elif share < 0.17:
        r.add(CARE, "Your face is small in the picture.", "Come closer: head and shoulders should fill the frame.")
    else:
        r.add(GOOD, f"Face: found in {seen} of {total} places I looked.")
    return r


def _crop(w: int, h: int, cx: float, cy: float) -> tuple:
    """The biggest 9:16 cut of the picture with the face in it."""
    if w / h > 9 / 16:
        cw, ch = round(h * 9 / 16 / 2) * 2, h // 2 * 2
        return int(np.clip(cx - cw / 2, 0, w - cw)), 0, cw, ch
    cw, ch = w // 2 * 2, min(h, round(w * 16 / 9 / 2) * 2)
    return 0, int(np.clip(cy - ch * 0.42, 0, h - ch)), cw, ch


@dataclass
class You:
    video: Path  # your clip, upright 1080 x 1920, 25 frames a second
    sound: Path  # a few clean seconds of your voice
    said: str  # what you say in those seconds
    print: np.ndarray  # what your voice is like, for comparing
    stills: list  # good pictures of you, for LTX to start from


def prepare(path, report: Report, folder: Path, tell) -> You:
    tell("Getting your clip ready")
    folder.mkdir(parents=True, exist_ok=True)
    x0, y0, w, h = report.box
    video = folder / "you.mp4"
    upright = f"crop={w}:{h}:{x0}:{y0},fps=25,scale={SIZE[0]}:{SIZE[1]}:flags=lanczos,setsar=1,format=yuv420p"
    save = ("-c:v", "libx264", "-preset", "fast", "-crf", 14, "-c:a", "aac", "-b:a", "192k", video)
    for filters in [f"{media.FROM_HDR},{upright}", upright] if media.info(path).hdr else [upright]:
        try:
            media.run("-t", 60, "-i", path, "-vf", filters, *save)
            break
        except Stop:  # a few ffmpeg builds can't convert HDR; a slightly pale picture beats none
            if filters == upright:
                raise
    x = media.sound(path, 24000)[: 60 * 24000]
    a, b, said = best_part(report.words)
    a, b = max(0, a - 0.12), min(len(x) / 24000, b + 0.18)
    piece = _tidy(x[int(a * 24000) : int(b * 24000)])
    sound = media.save_wav(folder / "your-voice.wav", piece, 24000)
    return You(video, sound, said, listen.voiceprint(media.sound(sound)), stills(video, report.words, folder))


def _tidy(x: np.ndarray) -> np.ndarray:
    """No rumble, a normal level, and soft edges."""
    x = x - x.mean()
    spectrum = np.fft.rfft(x)
    hz = np.fft.rfftfreq(len(x), 1 / 24000)
    x = np.fft.irfft(spectrum * np.clip((hz - 40) / 40, 0, 1), len(x))
    loud = np.sqrt(np.mean(x[np.abs(x) > np.abs(x).max() * 0.05] ** 2) + 1e-9)
    x = x * min(0.1 / loud, 0.95 / (np.abs(x).max() + 1e-9))
    edge = np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / 240)
    return (x * edge).astype(np.float32)


def best_part(heard: list, shortest: float = 4.0, longest: float = 11.0) -> tuple:
    """The best few seconds to copy the voice from: whole phrases, cut at real pauses. Returns (start, end, text)."""
    gap = [heard[i + 1][1] - heard[i][2] for i in range(len(heard) - 1)]
    pause = [1.0, *gap, 1.0]  # pause before word i, and after the last word
    best, found = -1.0, (0, len(heard) - 1)
    for i in range(len(heard)):
        for j in range(i + 3, len(heard)):
            length = heard[j][2] - heard[i][1]
            if length > longest:
                break
            if length < shortest and heard[-1][2] - heard[0][1] > shortest:
                continue
            quiet_edges = min(pause[i], 0.35) + min(pause[j + 1], 0.35)
            holes = sum(g - 0.8 for g in gap[i:j] if g > 0.8)
            sentence = 0.2 * (heard[j][0][-1:] in ".!?")
            score = min(length, 9) / 9 + quiet_edges * 2 + sentence - holes
            if score > best:
                best, found = score, (i, j)
    i, j = found
    return heard[i][1], heard[j][2], " ".join(words.say(w) for w, _, _ in heard[i : j + 1])


def stills(video: Path, heard: list, folder: Path, many: int = 4) -> list:
    """Sharp moments where you look at the camera with your mouth closed (between words), spread over the clip."""
    chosen, seconds = [], media.info(video).seconds
    for k, picture in enumerate(media.frames(video, *SIZE, 6.25)):
        at = k / 6.25
        talking = any(a - 0.06 < at < b + 0.1 for _, a, b in heard)
        faces = face.find(picture)
        if not faces:
            continue
        points = faces[0][1]
        square = cv2.warpAffine(picture, face.to_square(points), (512, 512))
        mouth = cv2.cvtColor(square[340:420, 195:317], cv2.COLOR_RGB2GRAY)
        eyes = cv2.cvtColor(square[205:275, 150:362], cv2.COLOR_RGB2GRAY)
        sharp = float(cv2.Laplacian(square, cv2.CV_32F).var()) ** 0.5
        chosen.append(
            (
                -1.5 * talking
                - float(mouth.std()) / 40
                + min(sharp, 30) / 30
                - face.turned(points)
                + float(eyes.std()) / 60,
                at,
                picture,
            )
        )
    if not chosen:
        raise Stop(
            "I can't find a clear picture of your face in the clip.", "Record again facing the camera in good light."
        )
    chosen.sort(key=lambda c: -c[0])
    kept = []
    for score, at, picture in chosen:
        if all(abs(at - other) > seconds / (many * 2) for _, other, _ in kept):
            kept.append((score, at, picture))
        if len(kept) == many:
            break
    paths = []
    for n, (_, _, picture) in enumerate(kept, 1):
        paths.append(media.save_picture(folder / f"still-{n}.png", picture))
    return paths
