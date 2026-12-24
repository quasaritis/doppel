"""LTX 2.3 on an NVIDIA card or Google Colab, through ComfyUI running quietly in the background.

The recipe is workflows/ltx23_talking_clip.json: ComfyUI's own "LTX-2.3: Image Audio to Video" template with the
prompt helper taken out, and the model files swapped for compressed ones that fit a 12 to 24 GB card.
"""

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import engines, machine, models
from ..paths import ENGINES, WORKFLOWS, Stop

APP = ENGINES / "comfy" / "ComfyUI"
PORT = 8199


def recipe(shot, words: str, vram: float, still: str, sound: str) -> dict:
    """The workflow with this shot's picture, sound and length filled in."""
    steps = {
        k: v
        for k, v in json.loads((WORKFLOWS / "ltx23_talking_clip.json").read_text(encoding="utf-8")).items()
        if not k.startswith("_")
    }
    width, height = (704, 1280) if vram >= 22 else (576, 1024)
    steps["ltx"]["inputs"]["unet_name"] = models.ltx_file(vram)
    steps["photo"]["inputs"]["image"] = still
    steps["voice"]["inputs"]["audio"] = sound
    steps["prompt"]["inputs"]["text"] = words
    steps["fit"]["inputs"].update(width=width, height=height)
    steps["blank"]["inputs"].update(width=width // 2, height=height // 2, length=shot.length)
    steps["noise 1"]["inputs"]["noise_seed"] = shot.seed
    steps["noise 2"]["inputs"]["noise_seed"] = shot.seed + 1
    steps["save"]["inputs"]["filename_prefix"] = f"doppel/{shot.out.stem}"
    return steps


class Comfy:
    def __init__(self, tell, extra: tuple = ()):
        self.tell, self.extra, self.url = tell, extra, f"http://127.0.0.1:{PORT}"

    def __enter__(self):
        self.tell("Starting ComfyUI", 0.0)
        self.log = open(engines.log("comfy-run"), "w", encoding="utf-8")
        self.server = subprocess.Popen(
            [
                str(engines.python("comfy")),
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                str(PORT),
                "--disable-auto-launch",
                *self.extra,
            ],
            cwd=APP,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        for _ in range(300):
            if self.server.poll() is not None:
                raise Stop(
                    "ComfyUI didn't start.", f"{engines.last_line('comfy-run')} (full log: {engines.log('comfy-run')})"
                )
            try:
                self._get("/system_stats")
                return self
            except OSError:
                time.sleep(1)
        self.__exit__()
        raise Stop("ComfyUI is taking too long to start.", "Close other heavy programs and try again.")

    def __exit__(self, *_):
        self.server.terminate()
        try:
            self.server.wait(20)
        except subprocess.TimeoutExpired:
            self.server.kill()
        self.log.close()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return json.load(r)

    def submit(self, steps: dict) -> str:
        request = urllib.request.Request(
            self.url + "/prompt", json.dumps({"prompt": steps}).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return json.load(r)["prompt_id"]
        except urllib.error.HTTPError as e:
            raise Stop("ComfyUI refused the workflow.", e.read().decode(errors="replace")[:600]) from e

    def wait(self, job: str) -> Path:
        while True:
            if self.server.poll() is not None:
                raise Stop(
                    "ComfyUI closed while making the video.",
                    "The computer most likely ran out of memory. Close other programs, or write shorter sentences.",
                )
            done = self._get(f"/history/{job}").get(job)
            if not done:
                time.sleep(1.5)
                continue
            if done["status"]["status_str"] != "success":
                wrong = next((m[1] for m in done["status"]["messages"] if m[0] == "execution_error"), {})
                raise Stop(
                    "LTX 2.3 stopped.",
                    f"{wrong.get('exception_type', '')} {wrong.get('exception_message', '')}".strip()[:500]
                    or "No details.",
                )
            for made in done["outputs"].values():
                for files in made.values():
                    for f in files if isinstance(files, list) else []:
                        if isinstance(f, dict) and str(f.get("filename", "")).endswith(".mp4"):
                            return APP / "output" / f.get("subfolder", "") / f["filename"]
            raise Stop("ComfyUI finished without a video.", f"See {engines.log('comfy-run')}.")

    def film(self, shot, words: str) -> None:
        inbox = APP / "input"
        inbox.mkdir(exist_ok=True)
        still, sound = f"doppel-{shot.still.name}", f"doppel-{shot.sound.name}"
        shutil.copy(shot.still, inbox / still)
        shutil.copy(shot.sound, inbox / sound)
        shutil.move(self.wait(self.submit(recipe(shot, words, machine.look().vram, still, sound))), shot.out)
