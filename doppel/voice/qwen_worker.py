"""Runs inside the Qwen3-TTS environment. Reads one JSON request per line, answers with "@@" + JSON.

First line:  {"backend": "nvidia" | "mac", "model", "reference", "said", "language"}
Then:        {"text", "out", "seed"}
"""

import json
import sys
import traceback
import wave


def answer(**what):
    sys.__stdout__.write("@@" + json.dumps(what) + "\n")
    sys.__stdout__.flush()


def save(path, x, rate):
    import numpy as np

    with wave.open(path, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(np.asarray(x, np.float32).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes())


def room(text):
    """Most codec frames (12.5 a second) a line may use, so a take that never stops can't run for minutes."""
    return int(12.5 * (4 + 0.9 * len(text.split())))


def nvidia(hello):
    import torch
    from qwen_tts import Qwen3TTSModel

    gpu = torch.cuda.is_available()
    model = Qwen3TTSModel.from_pretrained(
        hello["model"], device_map="cuda:0" if gpu else "cpu", dtype=torch.bfloat16 if gpu else torch.float32
    )
    you = model.create_voice_clone_prompt(ref_audio=hello["reference"], ref_text=hello["said"])

    def speak(text, out, seed):
        torch.manual_seed(seed)
        with torch.inference_mode():
            sounds, rate = model.generate_voice_clone(
                text=text, language=hello["language"], voice_clone_prompt=you, max_new_tokens=room(text)
            )
        save(out, sounds[0], rate)

    return speak


def mac(hello):
    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load_model

    model = load_model(hello["model"])

    def speak(text, out, seed):
        mx.random.seed(seed)
        parts = list(
            model.generate(
                text=text,
                ref_audio=hello["reference"],
                ref_text=hello["said"],
                lang_code=hello["language"].lower(),
                max_tokens=room(text),
            )
        )
        save(out, np.concatenate([np.array(p.audio, copy=False).reshape(-1) for p in parts]), parts[0].sample_rate)

    return speak


def main():
    sys.stdout = sys.stderr  # keep library chatter out of the answers
    speak = None
    for line in sys.stdin:
        ask = json.loads(line)
        try:
            if speak is None:
                speak = {"nvidia": nvidia, "mac": mac}[ask["backend"]](ask)
                answer(ready=True)
            else:
                speak(ask["text"], ask["out"], ask["seed"])
                answer(done=ask["out"])
        except Exception as e:  # noqa: BLE001 - everything goes back to the app as a readable answer
            traceback.print_exc()
            answer(error=f"{type(e).__name__}: {e}"[:400])


if __name__ == "__main__":
    main()
