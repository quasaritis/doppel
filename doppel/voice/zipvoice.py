"""LOW-END voice: ZipVoice, a 170 MB voice cloner that runs on the processor."""

import os

import numpy as np

from .. import media, models

# Each retake changes something, so the same mistake doesn't simply repeat: (speed, steps).
# Slower takes leave more room at the end, which is where the last words get swallowed.
TAKES = [(1.0, 4), (0.95, 5), (1.0, 6), (0.9, 6), (1.05, 5), (0.95, 8)]


class ZipVoice:
    name = "ZipVoice"

    def __init__(self, reference, said: str):
        self.reference, self.said = media.sound(reference, 24000), said

    def __enter__(self):
        import sherpa_onnx as so

        at = models.need("zipvoice")
        inside = at / "model"
        self.so = so
        self.tts = so.OfflineTts(
            so.OfflineTtsConfig(
                model=so.OfflineTtsModelConfig(
                    zipvoice=so.OfflineTtsZipvoiceModelConfig(
                        tokens=str(inside / "tokens.txt"),
                        encoder=str(inside / "encoder.int8.onnx"),
                        decoder=str(inside / "decoder.int8.onnx"),
                        data_dir=str(inside / "espeak-ng-data"),
                        lexicon=f"{inside / 'lexicon.txt'},{at / 'lexicon-en-us.txt'}",
                        vocoder=str(at / "vocos_24khz.onnx"),
                    ),
                    num_threads=max(1, min(8, (os.cpu_count() or 2) - (os.cpu_count() or 2) // 4)),
                    provider="cpu",
                )
            )
        )
        return self

    def __exit__(self, *_):
        self.tts = None

    def speak(self, text: str, out, take: int = 0):
        speed, steps = TAKES[take % len(TAKES)]
        ask = self.so.GenerationConfig()
        ask.reference_audio, ask.reference_sample_rate, ask.reference_text = self.reference, 24000, self.said
        ask.num_steps, ask.speed = steps, speed
        made = self.tts.generate(text, ask)
        return media.save_wav(out, np.array(made.samples, np.float32), made.sample_rate)
