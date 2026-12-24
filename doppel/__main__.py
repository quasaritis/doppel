"""python -m doppel              open the page
python -m doppel make me.mp4 script.txt   make a video without the page
python -m doppel check me.mp4             is this clip good enough?
python -m doppel computer                 which setup fits this computer?
python -m doppel setup --exact            download and install everything now
"""

import argparse
import sys
import time
from pathlib import Path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ask = argparse.ArgumentParser(
        prog="doppel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ask.add_argument(
        "--share", action="store_true", help="also give a web link that works from other devices (used on Colab)"
    )
    ask.add_argument("--no-browser", action="store_true")
    ask.add_argument("--port", type=int, default=7871)
    jobs = ask.add_subparsers(dest="job")
    m = jobs.add_parser("make", help="make a video from the command line")
    m.add_argument("video")
    m.add_argument("script", help="a text file, or the words themselves in quotes")
    m.add_argument(
        "--exact", action="store_true", help="use Qwen3-TTS + LTX 2.3 (default: whatever suits this computer)"
    )
    m.add_argument("--low-end", action="store_true", help="use the small models")
    m.add_argument(
        "--i-have-permission",
        action="store_true",
        help="this is me, or this person said yes to this video, and they are 18 or older",
    )
    m.add_argument("--language", default="English")
    m.add_argument("--title", default="")
    m.add_argument("--compare", action="store_true", help="show the real clip next to the clone for one line")
    m.add_argument("--no-captions", action="store_true")
    m.add_argument("--camera", choices=["handheld", "still"], default="handheld")
    m.add_argument("--energy", choices=["calm", "natural", "lively"], default="natural")
    m.add_argument("--out", type=Path, help="folder for the result")
    c = jobs.add_parser("check", help="check a clip")
    c.add_argument("video")
    jobs.add_parser("computer", help="show what this computer can run")
    s = jobs.add_parser("setup", help="install and download everything for a setup now")
    s.add_argument("--exact", action="store_true")
    a = ask.parse_args()

    from . import machine, pipeline
    from .paths import Stop

    here = machine.look()
    try:
        if a.job == "computer":
            print(here.describe(), here.advice(), sep="\n")
        elif a.job == "check":
            from . import clip, guide

            seen = clip.inspect(a.video)
            print(guide.verdict(seen))
            return 0 if seen.usable else 1
        elif a.job == "setup":
            from . import engines, models

            kind = here.kind if a.exact else ""
            if a.exact and not kind:
                raise Stop("This computer can't run LTX 2.3.", f"Use {machine.COLAB}")
            if kind:
                engines.install(kind, lambda text, part=0: print(text, flush=True))
            models.fetch(
                [
                    f
                    for files in models.wanted("exact" if a.exact else "low-end", kind, here.vram).values()
                    for f in files
                ],
                _ticker(),
            )
            print("Everything is ready.")
        elif a.job == "make":
            script = (
                Path(a.script).read_text(encoding="utf-8")
                if len(a.script) < 250 and Path(a.script).is_file()
                else a.script
            )
            order = pipeline.Order(
                a.video,
                script,
                "exact" if a.exact else "low-end" if a.low_end else here.best,
                a.i_have_permission,
                a.language,
                not a.no_captions,
                a.compare,
                a.title,
                a.camera,
                a.energy,
                a.out,
            )
            said = [""]

            def tell(step, detail, share):
                line = f"[{share * 100:3.0f}%] {pipeline.STEPS[step]}: {detail}"
                if line != said[0]:
                    print(line, flush=True)
                    said[0] = line

            done = pipeline.make(order, tell)
            r = done.report
            print(
                f"\n{r['words'] - r['words not confirmed']} of {r['words']} words confirmed, {r['retakes']} retakes, {r['minutes to make']} minutes."
            )
            for note in done.advice:
                print("!", note)
            print(done.video)
        else:
            from . import app

            app.run(a.share, not a.no_browser, a.port)
    except Stop as e:
        print(f"\n{e.what}\n{e.fix}", file=sys.stderr)
        return 1
    return 0


def _ticker():
    last = [0.0]

    def tick(done, total, name):
        if time.time() - last[0] > 5 or done >= total:
            last[0] = time.time()
            print(f"{done / 1e9:7.2f} of {total / 1e9:.2f} GB  {name}", flush=True)

    return tick


if __name__ == "__main__":
    sys.exit(main())
