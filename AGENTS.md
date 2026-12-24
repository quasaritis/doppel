# doppel, for AI coding assistants

If someone gave you this repo and said "use it" or "set it up", they want it **installed and running on their computer**, and usually a finished video at the end.

## 1. Install and run

Start it and let it install itself (Python and packages go into this folder, nothing else is touched):

- Windows: `start.bat`
- macOS / Linux: `./start.sh`

The page opens at <http://127.0.0.1:7871>. For work without the page, everything is also a command. After the first start, run these with `.venv/bin/python` in place of `python` (Windows: `.venv\Scripts\python.exe`):

```bash
python -m doppel computer                      # what can this computer run?
python -m doppel check me.mp4                  # is this clip good enough?
python -m doppel setup --exact                 # install and download the exact models now (or without --exact: the small ones)
python -m doppel make me.mp4 script.txt --i-have-permission          # suits the computer automatically
python -m doppel make me.mp4 script.txt --i-have-permission --exact  # Qwen3-TTS + LTX 2.3
```

`--i-have-permission` means: the person in the clip is the user, or said yes to this video, and is 18 or older. **Ask the user before you add it.** Don't assume.

## 2. Which setup

Run `computer` first and follow it.

- **Exact** (Qwen3-TTS + LTX 2.3): NVIDIA card with 12 GB or more, an Apple Silicon Mac with 32 GB or more, or Google Colab (`Doppel_Colab.ipynb`).
- **Low-end** (ZipVoice + EdTalk): everything else.

If the user wants the exact models and the computer is too small, send them to the Colab notebook. Don't try to force LTX onto a small card.

## 3. Check your own work

Don't say it's done until you have looked:

1. Read `my-videos/<date>/report.json`. `words not confirmed` should be 0 and `shots to look at` should be empty. Look at `not sure about` for each line.
2. If a word failed, it's usually a name or an abbreviation. Respell it in the script the way it sounds and make the video again.
3. Pull a few frames and look at the mouth, the captions and the edges of the face: `ffmpeg -ss 3 -i clone.mp4 -frames:v 1 frame.png`.
4. Tell the user what you checked and what you couldn't check.

## 4. When something breaks

| Symptom | Do this |
|---|---|
| Any error on the page | The first line says what happened, the second what to do. Full logs are in `engines/*.log`. |
| LTX runs out of memory | Shorter sentences (each sentence is one shot). Close other programs. Use Colab. |
| `ComfyUI refused the workflow` | A model file is missing or has another name. Compare `workflows/ltx23_talking_clip.json` with the files in `models/ltx`. |
| A download stops | Run it again. It continues where it stopped. |
| The voice doesn't sound like them | The clip is noisy or short. Record 20 to 30 quiet seconds. |

## 5. Where things are

| Path | What it does |
|---|---|
| `doppel/pipeline.py` | The whole workflow, step by step. Start reading here. |
| `doppel/clip.py` | Checks the uploaded clip, picks the best seconds of voice and the best stills |
| `doppel/words.py` | Cleans and splits the script, spells out numbers, compares it with what was heard |
| `doppel/record.py`, `doppel/listen.py` | Speak, listen, record again if a word is wrong |
| `doppel/voice/` | `qwen.py` (exact) and `zipvoice.py` (low-end) |
| `doppel/video/` | `ltx.py`, `ltx_comfy.py`, `ltx_mac.py` (exact) and `edtalk.py` (low-end) |
| `doppel/finish.py` | Captions, tag, side-by-side, loudness |
| `doppel/models.py` | Every model file: link, size, checksum |
| `doppel/engines.py` | Installs the big engines for the exact models, at pinned versions |
| `doppel/app.py`, `doppel/guide.py` | The page, and the words on it |

Tests: `uv run --group dev pytest -q`. They need no models and no graphics card.

After a change to `engines.py`, the LTX workflow or the Qwen worker, also run `.venv/bin/python tests/dry_run/run.py /an/empty/folder`. It installs the real engines there and sends two lines through Qwen3-TTS and LTX 2.3 with tiny stand-in weights. It works without a graphics card. The result is noise; what counts is the last line, `Everything fits together.`

## 6. Rules when changing the code

- Keep the permission tick, the safety check on the clip, and the "AI clone" tag. Don't add a way to switch them off.
- Keep `PROMPT` in `doppel/video/ltx.py` fixed. The app shows the person from the clip, in the same clothes and place, talking. Don't add a free text box for the scene.
- Keep the two setups separate. Don't quietly swap a small model into the exact setup.
- Write messages for someone who has never opened a terminal: what happened, then what to do.
