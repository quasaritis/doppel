"""The whole thing, start to finish: your video + your script -> your clone.

1. look at the clip          clip.py
2. cut the script into lines words.py
3. clone the voice and check every word   voice/  record.py  listen.py
4. make the picture          video/
5. captions, tag, loudness   finish.py
"""

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import clip, engines, finish, machine, media, models, record, voice, words
from .paths import VIDEOS, Stop

LANGUAGES = {
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "German": "de",
    "French": "fr",
    "Russian": "ru",
    "Portuguese": "pt",
    "Spanish": "es",
    "Italian": "it",
}
PROMISE = "This is me, or this person said yes to this video. They are 18 or older."
STEPS = ("Getting the models", "Looking at your clip", "Cloning your voice", "Making the picture", "Finishing touches")
SHARE = {
    "low-end": (0.02, 0.10, 0.30, 0.88, 1.0),
    "exact": (0.05, 0.10, 0.25, 0.94, 1.0),
}  # where each step ends on the progress bar


@dataclass
class Order:
    video: str
    script: str
    setup: str = "low-end"  # or "exact"
    promised: bool = False  # the person ticked PROMISE
    language: str = "English"
    captions: bool = True
    compare: bool = False  # show the real clip next to the clone for one line
    title: str = ""
    camera: str = "handheld"  # exact only
    energy: str = "natural"  # exact only
    folder: Path = None


@dataclass
class Result:
    video: Path
    folder: Path
    report: dict = field(default_factory=dict)
    advice: list = field(default_factory=list)


def check(order: Order) -> str:
    """Everything that can be checked before any slow work. Returns the engine kind for the exact models."""
    if not order.video:
        raise Stop("There is no video yet.", "Upload a clip of yourself talking in step 1.")
    if not re.search(r"\w", order.script or ""):
        raise Stop("There is no script yet.", "Type what your clone should say in step 2.")
    if not order.promised:
        raise Stop("One tick is missing.", f'Tick the box in step 3: "{PROMISE}"')
    if order.language not in LANGUAGES:
        raise Stop(f"{order.language} isn't supported.", "Choose one of: " + ", ".join(LANGUAGES) + ".")
    foreign = re.search(r"[\u0900-\u0dff]", order.script)
    if foreign:
        raise Stop(
            "The script is in an Indian script, and none of these voice models speak Hindi or other Indian languages.",
            "Write it in English.",
        )
    if order.setup == "low-end":
        return ""
    kind = machine.look().kind
    if not kind:
        raise Stop(
            "This computer can't run LTX 2.3.",
            f"Choose the low-end setup, or use the exact models for free here: {machine.COLAB}",
        )
    return kind


def make(order: Order, tell=lambda step, detail, share: None) -> Result:
    kind, started = check(order), time.time()
    ends = SHARE[order.setup]

    def at(step):
        first, last = (0.0, *ends)[step], ends[step]
        return lambda detail="", part=0.0: tell(step, detail, first + (last - first) * min(1.0, part))

    # 0. models
    here = machine.look()
    say = at(0)
    if order.setup == "exact":
        engines.install(kind, say)
    say("Checking the models")
    models.fetch(
        [f for files in models.wanted(order.setup, kind, here.vram).values() for f in files],
        lambda done, total, name: say(
            f"Downloading {name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB (only the first time)", done / max(1, total)
        ),
    )

    # 1. the clip
    say, code = at(1), LANGUAGES[order.language]
    folder = Path(order.folder or VIDEOS / time.strftime("%Y-%m-%d %H.%M.%S"))
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    say("Checking length, voice and face")
    seen = clip.inspect(order.video, code)
    if not seen.usable:
        what, fix = next((w, f) for level, w, f in seen.notes if level == clip.BAD)
        raise Stop(what, fix)
    you = clip.prepare(order.video, seen, work, say)

    # 2 + 3. the voice
    say = at(2)
    big = here.vram >= 22 or here.ram >= 63 and kind == "mac"
    lines = words.cut(order.script, 9.0 if order.setup == "low-end" else 9.0 if big else 5.5)
    with voice.engine(order.setup, kind, you.sound, you.said, order.language, say) as cloner:
        spoken = record.record(lines, cloner, you.print, work / "voice", code, say)

    # 4. the picture
    say, picture, shots = at(3), work / "picture.mp4", []
    if order.setup == "low-end":
        from .video import edtalk

        edtalk.make(you.video, spoken.file, picture, work, say)
        shutil.rmtree(work / "frames", ignore_errors=True)
    else:
        from .video import ltx

        shots = ltx.plan(spoken, you.stills, work / "shots")
        ltx.make(kind, shots, ltx.prompt(order.camera, order.energy), picture, say)

    # 5. the edit
    say = at(4)
    done = finish.finish(picture, spoken, you, folder / "clone.mp4", order.title, order.captions, order.compare, say)
    shutil.copy(spoken.file, folder / "voice.wav")
    result = Result(
        done,
        folder,
        {
            "setup": order.setup,
            "voice model": cloner.name,
            "picture model": "EdTalk"
            if order.setup == "low-end"
            else models.ltx_file(here.vram)
            if kind == "nvidia"
            else models.mac_ltx(here.ram),
            "computer": here.describe(),
            "video seconds": round(spoken.seconds, 1),
            "minutes to make": round((time.time() - started) / 60, 1),
            "loudness (LUFS)": round(media.loudness(done), 1),
            "shots to look at": {str(shot.number): shot.fault for shot in shots if shot.fault},
            **spoken.report(),
        },
    )
    result.advice = advise(result.report, spoken)
    (folder / "report.json").write_text(json.dumps(result.report, indent=2, ensure_ascii=False), encoding="utf-8")
    tell(len(STEPS) - 1, "Done", 1.0)
    return result


def advise(report: dict, spoken) -> list:
    """Plain words about anything the person should listen to again."""
    notes = []
    for n, line in enumerate(report["lines"]):
        if line["not sure about"]:
            m, s = divmod(int(spoken.starts[n]), 60)
            notes.append(
                f"Listen at {m}:{s:02}. I couldn't confirm: {', '.join(line['not sure about'][:4])}. If it's a name, write it the way it sounds and make the video again."
            )
    for number, fault in report["shots to look at"].items():
        m, s = divmod(int(spoken.starts[int(number) - 1]), 60)
        notes.append(f"Look at {m}:{s:02}. After three tries, {fault} there. Making the video again films new shots.")
    if report["lines"] and sum(x["voice match"] for x in report["lines"]) / len(report["lines"]) < 0.45:
        notes.append("The voice isn't very close to yours. A longer, quieter clip usually fixes that.")
    return notes
