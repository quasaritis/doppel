# How the guy in the video did it

The video: <https://www.instagram.com/reel/DhUIitahyvl/>. He clones himself from one 23-second clip, without paying for a video model or a voice model.

## What he used

| Job | What he names in the video | The exact model |
|---|---|---|
| Voice | Qwen3-TTS | [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) |
| Picture | LTX 2.3 | [`Lightricks/LTX-2.3`](https://huggingface.co/Lightricks/LTX-2.3), 22 billion parameters |
| Installing, running and checking it all | Claude, with the Opus model | Claude Opus 5.6 |
| Computer | A Mac | Any Apple Silicon Mac with enough memory |

The only thing he paid for was his Claude subscription. Both models are free to download.

**What he doesn't show:** the files, the commands, the settings, or which size of each model he picked. He asks people to comment "clone" for the setup prompt. So the last column is my match, not something he says:

- Qwen3-TTS comes in several versions, and only **Base** can copy a voice from a clip. 1.7B is the bigger, better one of the two Base sizes.
- LTX 2.3 comes as "dev" and "distilled". Distilled needs about 11 steps instead of 30 or more, which is what makes it bearable on a home computer. This repo uses distilled 1.1.

## How the pieces fit

1. **Take the clip apart.** Its sound teaches the voice model how you talk. A still from it shows the video model what you look like.
2. **Make the new voice.** Qwen3-TTS gets a few seconds of you, plus the words you said in them, and then reads the new script in your voice.
3. **Make the picture.** LTX 2.3 gets the still and the new voice, and films the person saying it. Lightricks calls this audio-to-video.
4. **Check and repeat.** Listen to the result, throw away bad takes, try again.
5. **Edit.** Captions, a side-by-side with the original clip, and that's the reel.

## The part that went wrong for him

He says the last couple of words "kept getting garbled up". That is the usual weak spot of voice clones. There are three places where it can happen, and this repo deals with each one:

| Where the ending breaks | What this repo does |
|---|---|
| The voice model stops too early or rushes the last words | Whisper listens to every line and compares it with the script. The last three words get their own check. A bad line is recorded again, up to six takes. |
| The video is a bit shorter than the sound | Every shot is filmed slightly longer than its line, then trimmed. |
| The video model re-creates the sound, and it comes out robotic | The sound from the video model is thrown away. The clean voice recording is put on the finished video. |

He doesn't say which of these he hit, so the table is about the problem in general.

## What is different here

- It's a page, not a chat: upload, paste, press.
- It also runs on a computer that can't handle LTX, with a separate set of small models.
- The finished video always carries an "AI clone" tag. He adds his own labels in the edit.
