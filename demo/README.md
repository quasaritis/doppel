# The example

| File | What it is |
|---|---|
| `original.mp4` | The clip that was uploaded: 18 seconds of someone talking |
| `script.txt` | The new words |
| `clone.mp4` | What came out |
| `report.json` | What the listening check heard, line by line |

Made through the page like any other video, with the low-end setup (ZipVoice + EdTalk), the options "Show my real video next to the clone for one line" and a title. Computer: 2 processor cores, 8 GB of memory, no graphics card. `clone.mp4` and `original.mp4` were compressed afterwards to keep the repo small.

The person isn't real. She is a CC0 character made with MPFB / MakeHuman (from the TalkingHead project), wearing a hat and scarf added for this clip, and her original voice is Kokoro's "Heart". No real person was cloned.

Make it yourself, after `start.bat` or `./start.sh` has run once:

```bash
.venv/bin/python -m doppel make demo/original.mp4 demo/script.txt --i-have-permission --low-end --compare --title "I never filmed this"
```
