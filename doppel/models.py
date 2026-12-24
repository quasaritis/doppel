"""Every model file the app uses: where it comes from, how big it is, and getting it onto the disk.

Two separate sets. EXACT is what the video uses: Qwen3-TTS for the voice and LTX 2.3 for the picture.
LOW-END is a small stand-in for each of them that runs on a normal laptop. Nothing is mixed.
"""

import hashlib
import shutil
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .paths import MODELS, Stop

HF = "https://huggingface.co"
GH = "https://github.com"
SHERPA = f"{GH}/k2-fsa/sherpa-onnx/releases/download"
FACE = f"{GH}/facefusion/facefusion-assets/releases/download"


@dataclass(frozen=True)
class File:
    path: str  # inside the models folder
    url: str
    size: int = 0  # bytes; 0 when the site has to be asked
    sha256: str = ""


# ---------------------------------------------------------------- used by both setups: listening and checking
CHECKERS = {
    "whisper": [
        File(f"whisper-small/{n}", f"{HF}/Systran/faster-whisper-small/resolve/main/{n}", s, h)
        for n, s, h in (
            ("config.json", 2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
            ("model.bin", 483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
            ("tokenizer.json", 2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            ("vocabulary.txt", 459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        )
    ],
    "speaker": [
        File(
            "speaker/voxceleb-campp.onnx",
            f"{SHERPA}/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx",
            29281675,
            "00eddc01af58afef93d870df1138e41711619b4b7c1c505b48106ee003daa833",
        )
    ],
    "face": [
        File(
            "face/yunet.onnx",
            f"{FACE}/models-3.4.0/yunet_2023_mar.onnx",
            232475,
            "490d79bc15c0e958d91c999c566c6a338b310ead96e0274dd004e59dd6abecb9",
        )
    ],
    "safety": [
        File(
            "safety/marqo-nsfw-384.onnx",
            f"{FACE}/models-3.3.0/nsfw_2.onnx",
            22489928,
            "5aae1806ce44e3c27fab0a7d44eed581dd25ca71a4387ff809a191c98239c1be",
        )
    ],
}

# ---------------------------------------------------------------- LOW-END: small models for a normal laptop
LOW_END = {
    "zipvoice": [
        File(
            "zipvoice/zipvoice.tar.bz2",
            f"{SHERPA}/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2",
            109162785,
            "77219c8b40f4ee8d73a7f902305ff6c1128ef9b54461c41b4ca6ed890b6c2803",
        ),
        File(
            "zipvoice/vocos_24khz.onnx",
            f"{SHERPA}/vocoder-models/vocos_24khz.onnx",
            54157409,
            "bcb3b970e384161c4d634f0bb9e999ff1c471b34c9bc0b1049a5014065ed3cc0",
        ),
        File(
            "zipvoice/lexicon-en-us.txt",
            f"{SHERPA}/tts-models/lexicon-en-us.txt",
            6305773,
            "8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a",
        ),
    ],
    "edtalk": [
        File(
            "edtalk/edtalk_256.onnx",
            f"{FACE}/models-3.3.0/edtalk_256.onnx",
            270681365,
            "c4dd933458814f280b9b4b94a6d6bd73a103ce8db9a531542831327c0a14d43e",
        )
    ],
}

# ---------------------------------------------------------------- EXACT: the models named in the video
_Q = f"{HF}/Qwen/Qwen3-TTS-12Hz-1.7B-Base/resolve/main"
QWEN = {
    "qwen": [
        File(f"Qwen3-TTS-12Hz-1.7B-Base/{n}", f"{_Q}/{n}", s)
        for n, s in (
            ("config.json", 4494),
            ("generation_config.json", 245),
            ("merges.txt", 1671839),
            ("model.safetensors", 3857413744),
            ("preprocessor_config.json", 127),
            ("speech_tokenizer/config.json", 2336),
            ("speech_tokenizer/configuration.json", 76),
            ("speech_tokenizer/model.safetensors", 682293092),
            ("speech_tokenizer/preprocessor_config.json", 234),
            ("tokenizer_config.json", 7344),
            ("vocab.json", 2776833),
        )
    ]
}

_U = f"{HF}/unsloth/LTX-2.3-GGUF/resolve/main"
LTX_SIZES = {  # the same LTX 2.3 (distilled 1.1), squeezed to fit different cards: smallest card memory in GB, file, bytes
    "Q6_K": (22, 17774906400),
    "Q4_K_M": (14.5, 14194441248),
    "Q3_K_M": (10.5, 10629508128),
}


def ltx_file(vram: float) -> str:
    quality = next((q for q, (need_gb, _) in LTX_SIZES.items() if vram >= need_gb), "Q3_K_M")
    return f"ltx-2.3-22b-distilled-1.1-{quality}.gguf"


def ltx(vram: float) -> dict:
    name = ltx_file(vram)
    size = LTX_SIZES[name.rsplit("-", 1)[1].removesuffix(".gguf")][1]
    return {
        "ltx": [
            File(f"ltx/diffusion_models/{name}", f"{_U}/distilled-1.1/{name}", size),
            File(
                "ltx/text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
                f"{_U}/text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
                2312144712,
            ),
            File(
                "ltx/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
                f"{HF}/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
            ),
            File(
                "ltx/vae/ltx-2.3-22b-distilled_video_vae.safetensors",
                f"{_U}/vae/ltx-2.3-22b-distilled_video_vae.safetensors",
                1452256522,
            ),
            File(
                "ltx/vae/ltx-2.3-22b-distilled_audio_vae.safetensors",
                f"{_U}/vae/ltx-2.3-22b-distilled_audio_vae.safetensors",
                364853140,
            ),
            File(
                "ltx/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
                f"{HF}/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            ),
        ]
    }


# On a Mac the same two models come converted for Apple chips; the engines fetch these by name.
MAC_QWEN = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"


def mac_ltx(ram: float) -> str:
    return "dgrauet/ltx-2.3-mlx-q8" if ram >= 31 else "dgrauet/ltx-2.3-mlx-q4"


def wanted(setup: str, kind: str = "", vram: float = 0) -> dict:
    """All files a setup needs, by group."""
    if setup == "low-end":
        return {**CHECKERS, **LOW_END}
    return {**CHECKERS, **(QWEN | ltx(vram) if kind == "nvidia" else {})}


def _asked_size(url: str) -> int:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD", headers={"User-Agent": "doppel"}), timeout=30
        ) as r:
            return int(r.headers.get("Content-Length") or 0)
    except OSError:
        return 0


def ready(f: File) -> bool:
    path = MODELS / f.path
    return path.exists() and (not f.size or path.stat().st_size == f.size)


def missing(groups: dict) -> list:
    return [f for files in groups.values() for f in files if not ready(f)]


def fetch(files: list, tell=lambda done, total, name: None) -> None:
    """Download what is missing. An interrupted download continues where it stopped."""
    files = [f for f in files if not ready(f)]
    if not files:
        return
    sizes = {f: f.size or _asked_size(f.url) for f in files}
    total, before = sum(sizes.values()), 0
    MODELS.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(MODELS).free
    if free < total * 1.05:
        raise Stop(
            f"Not enough disk space: the models need {total / 1e9:.1f} GB and this disk has {free / 1e9:.1f} GB free.",
            "Free some space, or move the doppel folder to a bigger drive and start again.",
        )
    for f in files:
        _one(f, sizes[f], lambda done, start=before, name=f.path.split("/")[-1]: tell(start + done, total, name))
        before += sizes[f]


def _one(f: File, size: int, tell) -> None:
    path = MODELS / f.path
    part = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    problem = ""
    for attempt in range(6):
        time.sleep(attempt and min(2**attempt, 15))  # give a weak connection a moment before trying again
        have = part.stat().st_size if part.exists() else 0
        if size and have == size:
            break
        if size and have > size:
            part.unlink()
            have = 0
        request = urllib.request.Request(
            f.url, headers={"User-Agent": "doppel", **({"Range": f"bytes={have}-"} if have else {})}
        )
        try:
            with (
                urllib.request.urlopen(request, timeout=60) as r,
                open(part, "ab" if have and r.status == 206 else "wb") as out,
            ):
                have = have if have and r.status == 206 else 0
                while block := r.read(1 << 20):
                    out.write(block)
                    have += len(block)
                    tell(have)
            if not size or have == size:
                break
            problem = "the connection dropped"
        except OSError as e:
            problem = str(e)
    else:
        raise Stop(
            f"Couldn't download {path.name} ({problem}).",
            "Check the internet connection and press the button again. It continues where it stopped.",
        )
    if f.sha256:
        digest = hashlib.sha256()
        with open(part, "rb") as fh:
            while block := fh.read(1 << 22):
                digest.update(block)
        if digest.hexdigest() != f.sha256:
            part.unlink()
            raise Stop(f"{path.name} arrived damaged.", "Press the button again to download it once more.")
    part.replace(path)


def need(group: str) -> Path:
    """The folder (or the only file) of a group, downloaded if it isn't here yet."""
    files = {**CHECKERS, **LOW_END, **QWEN}[group]
    fetch(files)
    first = MODELS / files[0].path
    if first.suffixes[-2:] == [".tar", ".bz2"]:
        inside = first.with_name("model")
        if not (inside / "done").exists():
            shutil.rmtree(inside, ignore_errors=True)
            with tarfile.open(first) as t:
                for m in t.getmembers():  # drop the archive's own top folder
                    m.name = m.name.partition("/")[2]
                    if m.name and (m.isfile() or m.isdir()):
                        t.extract(m, inside, filter="data")
            (inside / "done").touch()
        return first.parent
    return first if len(files) == 1 else first.parent
