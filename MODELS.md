# Models

Two separate sets. They are never mixed: you pick one on the page.

## Exact models (the ones in the video)

| Job | Model | Made by | Size | Licence |
|---|---|---|---|---|
| Voice | [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Qwen (Alibaba) | 4.5 GB | Apache 2.0 |
| Picture | [LTX 2.3 22B, distilled 1.1](https://huggingface.co/Lightricks/LTX-2.3) | Lightricks | see below | [LTX-2 Community Licence](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |
| Reads the instructions for LTX | [Gemma 3 12B](https://huggingface.co/Comfy-Org/ltx-2) (4-bit) | Google | 8.8 GB | Gemma terms |
| LTX helpers | text connectors, video VAE, audio VAE, 2x upscaler | Lightricks | 5.1 GB | LTX-2 Community Licence |

LTX 2.3 is 42 GB at full size. The app takes a compressed copy ([made by Unsloth](https://huggingface.co/unsloth/LTX-2.3-GGUF)) that fits the graphics card:

| Card memory | Copy | Size |
|---|---|---|
| 22 GB or more | Q6_K | 17.8 GB |
| 14.5 to 22 GB (this is what free Colab has) | Q4_K_M | 14.2 GB |
| 10.5 to 14.5 GB | Q3_K_M | 10.6 GB |

On a Mac, the same two models come converted for Apple chips: [`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16) and [`dgrauet/ltx-2.3-mlx-q8`](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8) (or `-q4` under 32 GB of memory).

## Low-end PC (small models)

| Job | Model | Made by | Size | Licence |
|---|---|---|---|---|
| Voice | [ZipVoice](https://github.com/k2-fsa/ZipVoice), distilled, 8-bit | k2-fsa (Xiaomi) | 170 MB | Apache 2.0 |
| Picture | [EdTalk](https://github.com/tanshuai0219/EDTalk), 256 px | Tan Shuai and others | 271 MB | Apache 2.0 |

ZipVoice was picked by measuring. On the demo voice it scored 0.85 for sounding like the original speaker, against 0.58 for Pocket TTS, at the same speed. EdTalk was picked over the better-known Wav2Lip because Wav2Lip may not be used commercially.

## Used by both, for checking

| Job | Model | Size | Licence |
|---|---|---|---|
| Listens to every line | [Whisper small](https://huggingface.co/Systran/faster-whisper-small) (OpenAI, via faster-whisper) | 486 MB | MIT |
| Tells if two voices match | [CAM++](https://github.com/wenet-e2e/wespeaker) (WeSpeaker) | 29 MB | see project |
| Finds the face | [YuNet](https://github.com/opencv/opencv_zoo) (OpenCV) | 0.2 MB | MIT |
| Refuses nudity | [nsfw-image-detection-384](https://huggingface.co/Marqo/nsfw-image-detection-384) (Marqo) | 22 MB | Apache 2.0 |

## Programs that run them

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0) and [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (Apache 2.0) on NVIDIA and Colab, [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) (MIT) and [mlx-audio](https://github.com/Blaizzy/mlx-audio) (MIT) on a Mac, [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache 2.0) for the small voice. They are downloaded when needed and are not part of this repo.

## Two licence points worth knowing

- **LTX 2.3** is free for companies that earn under $10 million a year. Above that you need a paid licence from Lightricks. Its rules also say you must make clear that a video is machine-made, and that you may not imitate people without their consent. That is why the "AI clone" tag can't be turned off.
- This is a summary, not legal advice. Read the licences before you use the videos in paid work.
