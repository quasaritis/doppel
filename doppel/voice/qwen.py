"""EXACT voice: Qwen3-TTS 1.7B Base, the model named in the video.

It lives in its own Python environment and runs as a separate program. When the voice is finished that
program closes, so the graphics card is completely free for LTX.
"""

import json
import os
import subprocess
from pathlib import Path

from .. import engines, models
from ..paths import MODELS, Stop

WORKER = Path(__file__).with_name("qwen_worker.py")


class Qwen:
    name = "Qwen3-TTS 1.7B"

    def __init__(self, kind: str, reference, said: str, language: str, tell):
        self.kind, self.tell = kind, tell
        self.hello = {
            "backend": kind,
            "model": models.MAC_QWEN if kind == "mac" else str(MODELS / "Qwen3-TTS-12Hz-1.7B-Base"),
            "reference": str(reference),
            "said": said,
            "language": language,
        }

    def __enter__(self):
        self.tell("Loading Qwen3-TTS")
        self.log = open(engines.log("qwen"), "w", encoding="utf-8")
        self.worker = subprocess.Popen(
            [str(engines.python("qwen")), str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            encoding="utf-8",
            env={**os.environ, "HF_HOME": str(MODELS / "huggingface"), "PYTHONUTF8": "1"},
        )
        try:
            self._ask(self.hello)
        except Stop:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.worker.stdin.close()
        try:
            self.worker.wait(30)
        except subprocess.TimeoutExpired:
            self.worker.kill()
        self.log.close()

    def _ask(self, message: dict) -> dict:
        try:
            self.worker.stdin.write(json.dumps(message) + "\n")
            self.worker.stdin.flush()
        except OSError:
            pass
        for line in self.worker.stdout:  # libraries sometimes print here too; answers start with a marker
            if line.startswith("@@"):
                answer = json.loads(line[2:])
                if "error" in answer:
                    raise Stop("Qwen3-TTS stopped.", answer["error"])
                return answer
        raise Stop("Qwen3-TTS closed by itself.", f"{engines.last_line('qwen')} (full log: {engines.log('qwen')})")

    def speak(self, text: str, out, take: int = 0):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self._ask({"text": text, "out": str(out), "seed": 1000 + take * 77})
        return Path(out)
