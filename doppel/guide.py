"""The words on the page: what to do, in order, for someone who has never done this."""

from . import clip, machine, models, words

RECORD = """
1. Prop your phone up at eye level and look at the camera.
2. Talk about anything for **15 to 30 seconds**. Your day is fine.
3. Quiet room, no music. Light on your face, not behind you.
4. Keep your hands and the mic away from your mouth.
"""

SCRIPT = """
- Write it the way you talk. Short sentences come out best.
- End every sentence with a full stop. Each sentence becomes one shot.
- Odd names: write them as they sound. "Siobhan" could be "shi vawn".
- English works best. Hindi doesn't work: none of these voice models speak it.
"""

AFTER = """
1. Watch it once with sound. If a word is off, change that sentence and make it again.
2. Save it to your phone.
3. When you post, turn on the **AI label** (Instagram: *Add AI label*. YouTube: *Altered content: Yes*).
"""


def models_table() -> str:
    m = machine.look()
    ltx = models.ltx_file(m.vram) if m.kind != "mac" else models.mac_ltx(m.ram)
    return f"""
| | Exact models (from the video) | Low-end PC |
|---|---|---|
| Voice | Qwen3-TTS 1.7B Base | ZipVoice |
| Picture | LTX 2.3 (`{ltx}`) | EdTalk |
| What you get | A new video of you, filmed by the AI | Your own clip, with new lips |
| Needs | NVIDIA card with 12 GB+, a Mac with 32 GB, or Colab | Any Windows, Mac or Linux computer with 8 GB of memory |
| Download | 27 to 37 GB, depending on the card | 1 GB |
"""


def length(script: str) -> str:
    lines = words.cut(script or "")
    if not lines:
        return ""
    seconds = sum(x.seconds for x in lines) + 0.3 * len(lines)
    note = " That's long for one video. Under 60 seconds works best." if seconds > 75 else ""
    return f"About **{seconds:.0f} seconds**, in {len(lines)} {'shot' if len(lines) == 1 else 'shots'}.{note}"


def verdict(report: clip.Report) -> str:
    mark = {clip.GOOD: "✅", clip.CARE: "⚠️", clip.BAD: "⛔"}
    rows = [f"{mark[level]} {what} {fix}".strip() for level, what, fix in report.notes]
    end = (
        "**This clip works. Go to step 2.**"
        if report.usable
        else "**This clip won't work. Fix the ⛔ line and upload again.**"
    )
    return "\n\n".join([*rows, end])
