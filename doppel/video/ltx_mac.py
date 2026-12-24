"""LTX 2.3 on Apple Silicon, through ltx-2-mlx (https://github.com/dgrauet/ltx-2-mlx)."""

import os
import subprocess

from .. import engines, machine, models
from ..paths import ENGINES, MODELS, Stop


def command(shot, words: str, ram: float) -> list:
    width, height = (704, 1280) if ram >= 63 else (576, 1024)
    return [
        str(ENGINES / "ltx" / ".venv" / "bin" / "ltx-2-mlx"),
        "a2v",
        "--distilled",
        "--model",
        models.mac_ltx(ram),
        *(["--low-ram"] if ram < 47 else []),
        "--prompt",
        words,
        "--audio",
        str(shot.sound),
        "--image",
        str(shot.still),
        "0",
        "1.0",
        "--height",
        str(height),
        "--width",
        str(width),
        "--frames",
        str(shot.length),
        "--frame-rate",
        "25",
        "--seed",
        str(shot.seed),
        "--output",
        str(shot.out),
    ]


class Mac:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def film(self, shot, words: str) -> None:
        shot.out.unlink(missing_ok=True)
        with open(engines.log("ltx-run"), "a", encoding="utf-8") as log:
            code = subprocess.run(
                command(shot, words, machine.look().ram),
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "HF_HOME": str(MODELS / "huggingface")},
            ).returncode
        if code or not shot.out.exists():
            raise Stop(
                "LTX 2.3 stopped.",
                f"{engines.last_line('ltx-run')} If it says it ran out of memory, close other apps or make the script lines shorter.",
            )
