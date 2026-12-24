"""Installing and finding the big engines for the exact models. Each gets its own Python environment.

NVIDIA / Colab:  engines/qwen (Qwen3-TTS)  +  engines/comfy (ComfyUI, which runs LTX 2.3)
Mac:             engines/qwen (mlx-audio)  +  engines/ltx  (ltx-2-mlx, which runs LTX 2.3)

Versions are pinned to the ones this app was written against.
"""

import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import models
from .paths import ENGINES, HOME, MODELS, Stop

COMFY = "25c0ed2844592eb4cf4a49513dd3822c0d4991e5"
COMFY_GGUF = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
LTX_MLX = "cfdb10dcae50a1eb444c1412bb059a9c823c24ae"
TORCH = ["torch==2.9.1", "torchvision==0.24.1", "torchaudio==2.9.1"]
WINDOWS = os.name == "nt"
# The CUDA 12.8 build runs on every card from the RTX 20 series and Colab's T4 up to the RTX 50 series. On Linux it's
# what the normal package index gives for this version. On Windows that index only has the build without CUDA.
CUDA = ["--torch-backend=cu128"] if WINDOWS else []


def uv() -> list:
    """uv installs Python and packages. start.bat / start.sh put a copy in tools/."""
    here = HOME / "tools" / ("uv.exe" if WINDOWS else "uv")
    if here.exists():
        return [str(here)]
    if shutil.which("uv"):
        return ["uv"]
    return [sys.executable, "-m", "uv"]


def python(name: str) -> Path:
    return ENGINES / name / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def log(name: str) -> Path:
    ENGINES.mkdir(parents=True, exist_ok=True)
    return ENGINES / f"{name}.log"


def last_line(name: str) -> str:
    try:
        lines = [x.strip() for x in log(name).read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        return lines[-1][:300] if lines else "It left no message."
    except OSError:
        return "It left no message."


def _stamp(kind: str) -> str:
    return " ".join([kind, COMFY[:9], COMFY_GGUF[:9], LTX_MLX[:9], *TORCH, *CUDA])


def installed(kind: str) -> bool:
    mark = ENGINES / "installed.txt"
    return mark.exists() and mark.read_text().strip() == _stamp(kind)


def _run(name: str, *cmd, cwd=None) -> None:
    env = {
        **os.environ,
        "UV_CACHE_DIR": str(HOME / "tools" / "cache"),
        "UV_PYTHON_INSTALL_DIR": str(HOME / "tools" / "python"),
    }
    env.pop("VIRTUAL_ENV", None)
    with open(log(name), "a", encoding="utf-8") as out:
        out.write(f"\n$ {' '.join(map(str, cmd))}\n")
        out.flush()
        if subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=out, stderr=subprocess.STDOUT, env=env).returncode:
            raise Stop(
                "Installing the engine stopped.",
                f"{last_line(name)} (full log: {log(name)}). Usually the internet dropped: press the button again.",
            )


def _source(repo: str, commit: str, into: Path) -> None:
    """The code of a GitHub project at one exact version. No git needed."""
    if (into / ".version").exists() and (into / ".version").read_text() == commit:
        return
    shutil.rmtree(into, ignore_errors=True)
    try:
        with urllib.request.urlopen(f"https://github.com/{repo}/archive/{commit}.zip", timeout=120) as r:
            pack = zipfile.ZipFile(io.BytesIO(r.read()))
    except OSError as e:
        raise Stop(
            f"Couldn't download {repo} ({e}).", "Check the internet connection and press the button again."
        ) from e
    fresh = into.with_name(into.name + "-new")
    shutil.rmtree(fresh, ignore_errors=True)
    pack.extractall(fresh)
    next(fresh.iterdir()).rename(into)
    fresh.rmdir()
    (into / ".version").write_text(commit)


def _env(name: str) -> None:
    if not python(name).exists():
        _run(name, *uv(), "venv", "--python", "3.12", ENGINES / name / ".venv")


def install(kind: str, tell) -> None:
    if installed(kind):
        return
    ENGINES.mkdir(parents=True, exist_ok=True)
    if kind == "mac":
        tell("Installing Qwen3-TTS for Mac", 0.1)
        _env("qwen")
        _run("qwen", *uv(), "pip", "install", "--python", python("qwen"), "mlx-audio==0.6.13")
        tell("Installing LTX 2.3 for Mac", 0.5)
        _source("dgrauet/ltx-2-mlx", LTX_MLX, ENGINES / "ltx")
        _run("ltx", *uv(), "sync", "--python", "3.12", cwd=ENGINES / "ltx")
    else:
        tell("Installing Qwen3-TTS (a few minutes, only once)", 0.05)
        _env("qwen")
        _run("qwen", *uv(), "pip", "install", "--python", python("qwen"), *CUDA, TORCH[0], TORCH[2], "qwen-tts==0.1.1")
        tell("Installing ComfyUI, which runs LTX 2.3 (a few minutes, only once)", 0.45)
        app = ENGINES / "comfy" / "ComfyUI"
        (ENGINES / "comfy").mkdir(exist_ok=True)
        _source("Comfy-Org/ComfyUI", COMFY, app)
        _source("city96/ComfyUI-GGUF", COMFY_GGUF, app / "custom_nodes" / "ComfyUI-GGUF")
        _env("comfy")
        _run(
            "comfy",
            *uv(),
            "pip",
            "install",
            "--python",
            python("comfy"),
            *CUDA,
            *TORCH,
            "-r",
            app / "requirements.txt",
            "-r",
            app / "custom_nodes" / "ComfyUI-GGUF" / "requirements.txt",
        )
        where = (MODELS / "ltx").as_posix()
        (app / "extra_model_paths.yaml").write_text(
            f'doppel:\n  base_path: "{where}"\n  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  latent_upscale_models: latent_upscale_models\n',
            encoding="utf-8",
        )
    (ENGINES / "installed.txt").write_text(_stamp(kind))


def ready(kind: str, vram: float) -> bool:
    return installed(kind) and not models.missing(models.wanted("exact", kind, vram))
