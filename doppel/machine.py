"""What is this computer, and which setup can it really run?"""

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache

LOW, EXACT = "low-end", "exact"
COLAB = "https://colab.research.google.com/github/quasaritis/doppel/blob/main/Doppel_Colab.ipynb"


@dataclass
class Machine:
    system: str  # "Windows", "Mac", "Linux" or "Google Colab"
    chip: str
    ram: float  # GB
    gpu: str  # NVIDIA card name, or ""
    vram: float  # GB
    apple: bool

    @property
    def kind(self) -> str:
        """Which version of the exact models fits this computer: "mac", "nvidia" or ""."""
        if self.apple and self.ram >= 15:
            return "mac"
        return "nvidia" if self.vram >= 10.5 else ""

    @property
    def comfortable(self) -> bool:
        """True when the exact models should run without a fight."""
        return (self.kind == "mac" and self.ram >= 31) or self.vram >= 14.5

    @property
    def best(self) -> str:
        return EXACT if self.comfortable else LOW

    def describe(self) -> str:
        parts = [
            self.system,
            self.chip if self.apple else self.gpu and f"{self.gpu} ({self.vram:.0f} GB)" or "no NVIDIA card",
            f"{self.ram:.0f} GB memory",
        ]
        return " · ".join(p for p in parts if p)

    def advice(self) -> str:
        if self.comfortable:
            return "This computer can run the **exact models from the video**, so that setup is selected."
        if self.kind:
            return f"This computer can run the exact models, but slowly. **Low-end** is selected. For the exact models without the wait, use the [free Colab page]({COLAB})."
        return f"This computer is too small for LTX 2.3 (it needs an NVIDIA card with 12 GB or more, or an Apple Silicon Mac), so the **low-end** setup is selected. For the exact models, use the [free Colab page]({COLAB})."


def _ask(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram() -> float:
    if platform.system() == "Windows":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "a", "b", "c", "d", "e", "f")
            ]

        s = Status()
        s.length = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total / 2**30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


@lru_cache
def look() -> Machine:
    system = {"Darwin": "Mac"}.get(platform.system(), platform.system())
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        system = "Google Colab"
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    gpu, vram = "", 0.0
    if shutil.which("nvidia-smi"):
        rows = [
            r.rsplit(",", 1)
            for r in _ask("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").splitlines()
            if "," in r
        ]
        cards = [(name.strip(), float(mb) / 1024) for name, mb in rows if mb.strip().replace(".", "").isdigit()]
        if cards:
            gpu, vram = max(cards, key=lambda c: c[1])
    return Machine(
        system,
        _ask("sysctl", "-n", "machdep.cpu.brand_string") if apple else platform.processor(),
        _ram(),
        gpu,
        vram,
        apple,
    )
