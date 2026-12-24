# doppel

Upload a short video of yourself, paste a script, press one button. You get a video of you saying it.

![You upload a clip, you type a script, you get a video of the person saying it](docs/doppel.gif)

This is a working version of [this Instagram reel](https://www.instagram.com/reel/DhUIitahyvl/), where someone clones himself for free with **Qwen3-TTS** (voice) and **LTX 2.3** (video). It uses the same two models, and it has a second, separate setup with small models for a **low-end PC**.

## Make your first one

Before you start, record **15 to 30 seconds of yourself talking** to the camera, in a quiet room. Then pick a route.

### Route A: the exact models, on any computer or phone

Uses Google Colab, which lends you a graphics card for free.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/quasaritis/doppel/blob/main/Doppel_Colab.ipynb)

1. Press the button above and sign in with a Google account.
2. In the menu: **Runtime > Change runtime type > T4 GPU > Save**.
3. Press the ▶ button and wait. It downloads about 33 GB onto Google's computer, not yours.
4. Click the link that ends in **gradio.live**. The page opens: upload your video, paste your script, press **Make my clone**.

### Route B: your own Windows PC, even a weak one

1. On this page press the green **Code** button, then **Download ZIP**. Unzip it on a drive with 5 GB free.
2. Double-click **`start.bat`**. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.
3. Wait until the page opens in your browser. Upload, paste, press **Make my clone**.

It installs everything by itself, inside that one folder. To remove it, delete the folder.

### Route C: a Mac

Same as Route B, but open Terminal in the folder and run `./start.sh`. With 32 GB of memory or more, it runs the exact models, like in the reel.

The page checks your clip before it starts, and tells you what to fix if the clip won't work:

<img src="docs/page.jpg" width="640" alt="The page: three steps on the left, the finished clone on the right">

## The models

| | Exact models (from the reel) | Low-end PC |
|---|---|---|
| Voice | [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | [ZipVoice](https://github.com/k2-fsa/ZipVoice) |
| Picture | [LTX 2.3 22B, distilled](https://huggingface.co/Lightricks/LTX-2.3) | [EdTalk](https://github.com/tanshuai0219/EDTalk) |
| What you get | A new video of you, filmed by the AI | Your own clip, with new lips |
| Needs | NVIDIA card with 12 GB or more, a Mac with 32 GB, or Colab | Any computer with 8 GB of memory. No graphics card needed |
| Download | 27 to 37 GB, depending on the card | 1 GB |

The page looks at your computer and selects the right one. All files, sizes and licences: [MODELS.md](MODELS.md).

## How it works

1. **Looks at your clip.** Is it long enough, is the voice clear, is there one face, facing the camera?
2. **Clones your voice** and reads the script, one sentence at a time.
3. **Checks its own work.** Whisper listens to every sentence and compares it with your script, word by word. A swallowed or garbled word means that sentence is recorded again, up to six takes. The last three words get an extra check, because that's where clones usually break. (It's also what went wrong for the guy in the reel.)
4. **Makes the picture.** LTX 2.3 films you saying each sentence, or EdTalk redraws your lips.
5. **Finishes it.** 9:16, captions that follow each word, even loudness, and an "AI clone" tag.

More detail: [how the guy in the video did it](docs/HOW-THE-VIDEO-DID-IT.md).

## The example in this repo

Everything in [`demo/`](demo) came out of this app:

| File | What it is |
|---|---|
| [`original.mp4`](demo/original.mp4) | The uploaded clip |
| [`script.txt`](demo/script.txt) | The script |
| [`clone.mp4`](demo/clone.mp4) | The finished video |
| [`report.json`](demo/report.json) | What the listening check heard, line by line |

It was made with the **low-end setup** on 2 processor cores, 8 GB of memory and no graphics card. It took 8.3 minutes for 18 seconds of video, and all 58 words were confirmed. In an earlier run of the same script, the check caught three bad takes and recorded them again by itself.

The person isn't real. She is a free 3D character, because a demo shouldn't clone somebody.

**What has and hasn't been tested**

- **Low-end setup:** tested from a fresh download to a finished video, on Linux and in a real browser.
- **Exact models:** the app's own installer, Qwen3-TTS, ComfyUI and the whole LTX 2.3 workflow ran from start to finish, but with tiny stand-in weights, because the test computer had no graphics card. [`tests/dry_run`](tests/dry_run/run.py) repeats that with one command.
- **Not tested yet:** a video with the real LTX 2.3 weights, the Colab page, Windows and Mac. If something breaks there, please [open an issue](https://github.com/quasaritis/doppel/issues) with the message you see.

## Let an AI assistant do it

The person in the reel had Claude install and run everything. You can do the same. Paste this into Claude Code, or any assistant that can run commands on your computer:

> Set up https://github.com/quasaritis/doppel on this computer and make a video with it. Follow its AGENTS.md. My clip is `me.mp4` and my script is in `script.txt`. The person in the clip is me, and I'm over 18. Use the exact models if this computer can run them, otherwise the low-end setup. Check the finished video yourself before you show it to me: every word, the lips, the captions and the last sentence.

Or use it from the command line, after the first start. On Windows, write `.venv\Scripts\python.exe` instead of `.venv/bin/python`:

```bash
.venv/bin/python -m doppel check me.mp4
.venv/bin/python -m doppel make me.mp4 script.txt --i-have-permission
```

## Good to know

- **Only clone yourself, or an adult who said yes.** The app asks every time.
- The app can't put you in another place or other clothes. It only makes the person from the clip talk. That's on purpose.
- The "AI clone" tag can't be turned off. The LTX licence asks for a clear label. Instagram and YouTube also want realistic AI videos labelled.
- **No Hindi.** Neither voice model speaks it. Low-end knows English and Chinese. The exact models add Japanese, Korean, German, French, Russian, Portuguese, Spanish and Italian.
- LTX 2.3 is free for companies that earn less than $10 million a year. The other licences are in [MODELS.md](MODELS.md).

## Problems

| What you see | What to do |
|---|---|
| "I can't hear enough talking" or "I can't find a face" | Record again: closer, brighter, quieter, looking at the camera |
| A name sounds wrong | Write it the way it sounds, and make the video again |
| The voice isn't close to yours | Use 20 to 30 seconds without music or noise |
| "Ran out of memory" with the exact models | Shorter sentences, or use Colab |
| Colab: "Cannot connect to GPU backend" | The free daily limit is used up. Try tomorrow, or use the low-end setup |
| Anything else | The red box on the page says what happened and what to do. Logs are in `engines/` |

## Credits

Qwen3-TTS by the Qwen team, LTX 2.3 by Lightricks, ZipVoice by k2-fsa, EdTalk by Tan Shuai and others, Whisper by OpenAI. The workflow is based on ComfyUI's own "LTX-2.3: Image Audio to Video" template. Font: Archivo (OFL). Demo character: MPFB / MakeHuman, CC0, from [TalkingHead](https://github.com/met4citizen/TalkingHead). Her original voice: Kokoro.

The code in this repo is [MIT](LICENSE).
