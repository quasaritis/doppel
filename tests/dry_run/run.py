"""Sends one short script through the exact route (Qwen3-TTS + LTX 2.3) without a graphics card and without 33 GB of models.

It installs the real engines and gives them tiny random stand-ins: same file names, same layout, nonsense numbers.
The result looks and sounds like noise. What it proves is that every program, version, file name, workflow step
and setting fits together, from the voice to the finished shots.

    .venv/bin/python tests/dry_run/run.py /an/empty/folder        (needs about 15 GB, most of it is PyTorch)
"""

import functools
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
home = Path(sys.argv[1]).resolve()
home.mkdir(parents=True, exist_ok=True)
os.environ["DOPPEL_HOME"] = str(home)  # its own engines and models, so it never touches the real ones
sys.path.insert(0, str(REPO))

from doppel import engines, machine, media, models, record, words  # noqa: E402
from doppel.paths import MODELS  # noqa: E402
from doppel.video import ltx, ltx_comfy  # noqa: E402
from doppel.voice.qwen import Qwen  # noqa: E402

started = time.time()


def tell(what, part=0.0):
    print(f"[{time.time() - started:5.0f} s] {what}", flush=True)


# 1. the real engines, installed by the app itself
engines.install("nvidia", tell)

# 2. the stand-ins
vram = machine.look().vram
tell("Making the stand-ins")
for engine, script, *extra in (
    ("qwen", "stand_in_qwen.py", MODELS / "Qwen3-TTS-12Hz-1.7B-Base"),
    ("comfy", "stand_in_ltx.py", MODELS / "ltx", ltx_comfy.APP, models.ltx_file(vram)),
):
    command = [engines.python(engine), HERE / script, *extra]
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stdout + done.stderr)
shutil.copy(HERE / "stand_in_words.py", ltx_comfy.APP / "custom_nodes")

# 3. the voice: the real qwen-tts package, driven by the app
work = home / "work"
work.mkdir(exist_ok=True)
clip = REPO / "demo" / "original.mp4"
mine = media.save_wav(work / "mine.wav", media.sound(clip, 24000)[48000 : 48000 + 24000 * 6], 24000)
script = words.cut("This is the first line. And this is the second one.")
with Qwen("nvidia", mine, "Something I said in the clip.", "English", tell) as cloner:
    takes = [cloner.speak(line.text, work / f"line-{n}.wav", 0) for n, line in enumerate(script)]
tell(f"{cloner.name} spoke {len(takes)} lines: " + ", ".join(f"{media.info(t).seconds:.1f} s" for t in takes))

# 4. the picture: the app's own workflow in the real ComfyUI, only smaller, and without the 9 GB text reader
real_recipe, real_comfy = ltx_comfy.recipe, ltx_comfy.Comfy


def small(shot, prompt, *rest):
    steps = real_recipe(shot, prompt, *rest)
    steps.pop("reader")
    steps["prompt"] = {"class_type": "StandInWords", "inputs": {"text": prompt}}
    steps["fit"]["inputs"].update(width=192, height=320)
    steps["blank"]["inputs"].update(width=96, height=160)
    return steps


ltx_comfy.recipe = small
ltx_comfy.Comfy = functools.partial(real_comfy, extra=() if vram else ("--cpu",))
ltx.look = lambda path: "" if media.info(path).seconds else "it came out empty"  # there is no face in the noise

second = 24000
sound = [media.sound(t, second)[:second] for t in takes]  # one second of each line is enough
starts = [0.2, 1.5]
track = media.np.zeros(round(2.8 * second), media.np.float32)
for at, part in zip(starts, sound):
    track[round(at * second) : round(at * second) + len(part)] = part
voice = record.Voice(
    media.save_wav(work / "voice.wav", track, second), 2.8, script, starts, [1.2, 2.5], [[(0.2, 1.2)], [(1.5, 2.5)]], []
)
media.run("-ss", 1, "-i", clip, "-frames:v", 1, work / "still.png")
shots = ltx.plan(voice, [work / "still.png"], work / "shots")
film = ltx.make("nvidia", shots, ltx.prompt(), work / "picture.mp4", tell)
about = media.info(film)
tell(
    f"LTX 2.3 filmed {len(shots)} shots: {about.width}x{about.height}, {about.seconds:.2f} s for a {voice.seconds} s voice"
)
if abs(about.seconds - voice.seconds) > 0.1:
    sys.exit("The film and the voice don't have the same length.")
tell("Everything fits together.")
