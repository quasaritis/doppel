"""The page: upload a video, paste a script, press one button."""

import html
import queue
import threading
import traceback

import gradio as gr

from . import clip, guide, machine, pipeline
from .paths import FONTS, VIDEOS, Stop

COLOURS = {
    "ink": "#14171c",
    "page": "#e9edf0",
    "card": "#ffffff",
    "line": "#cfd6dc",
    "soft": "#56616c",
    "sun": "#ffc93c",
    "pine": "#1d5650",
}

CSS = """
@font-face { font-family: Archivo; font-weight: 800; src: url('/gradio_api/file=%(fonts)s/Archivo-ExtraBold.ttf'); }
@font-face { font-family: Archivo; font-weight: 400; src: url('/gradio_api/file=%(fonts)s/Archivo-Regular.ttf'); }
@font-face { font-family: Archivo; font-weight: 600; src: url('/gradio_api/file=%(fonts)s/Archivo-SemiBold.ttf'); }
body, gradio-app { background: %(page)s !important; }
.gradio-container { background: %(page)s !important; max-width: 1180px !important; margin: 0 auto !important; padding: 12px 20px 60px !important; }
#top { padding: 26px 0 6px; }
#top h1 { font: 800 clamp(44px, 7vw, 78px)/.92 Archivo, sans-serif; letter-spacing: -.035em; margin: 0; color: %(ink)s; position: relative; display: inline-block; }
#top h1::before { content: 'doppel'; position: absolute; left: .075em; top: .055em; color: %(sun)s; z-index: 0; }
#top h1 span { position: relative; z-index: 1; }
#top p { font-size: 18px; line-height: 1.45; color: %(soft)s; margin: 14px 0 0; max-width: 56ch; }
.step { background: %(card)s !important; border: 1px solid %(line)s !important; border-radius: 14px !important; padding: 20px 22px !important; gap: 12px !important; }
.step h2 { font: 800 23px/1.15 Archivo, sans-serif !important; letter-spacing: -.012em; margin: 0 !important; color: %(ink)s; display: flex; align-items: center; gap: 11px; }
.step h2 b { font: 800 16px/30px Archivo, sans-serif; width: 30px; height: 30px; border-radius: 50%%; background: %(ink)s; color: %(sun)s; text-align: center; flex: none; }
#top, .step .html-container { padding-left: 0 !important; padding-right: 0 !important; }
.step .block { border-color: %(line)s; }
.step .plain, .step .plain > .block { border: 0 !important; padding: 0 !important; background: none !important; }
.step input[type=checkbox] { width: 20px; height: 20px; } .step label span { line-height: 1.4; }
#promise { border: 2px solid %(ink)s !important; border-radius: 10px !important; padding: 14px 16px !important; } #promise span { font-weight: 600; }
#halt { background: none !important; border: 1.5px solid %(soft)s !important; color: %(ink)s !important; }
@media (min-width: 900px) { #side { position: sticky; top: 14px; align-self: flex-start; } }
#go { font: 800 21px/1 Archivo, sans-serif !important; background: %(sun)s !important; color: %(ink)s !important; border: 0 !important; border-radius: 12px !important; padding: 19px !important; box-shadow: none !important; }
#go:hover { background: #ffd666 !important; } #go:focus-visible { outline: 3px solid %(pine)s !important; outline-offset: 2px; }
#go:disabled { opacity: .55; }
.track { list-style: none; margin: 0 !important; padding: 0 !important; display: grid; gap: 9px; }
.track li { display: grid; grid-template-columns: 24px 1fr; gap: 10px; color: %(soft)s; font-size: 16px; line-height: 1.4; margin: 0 !important; }
.track i { width: 22px; height: 22px; border-radius: 50%%; border: 2px solid %(line)s; box-sizing: border-box; margin-top: 1px; }
.track .done i { background: %(pine)s; border-color: %(pine)s; position: relative; }
.track .done i::after { content: ''; position: absolute; left: 6px; top: 2px; width: 5px; height: 9px; border: solid #fff; border-width: 0 2.5px 2.5px 0; transform: rotate(42deg); }
.track .now { color: %(ink)s; font-weight: 600; } .track .now i { border-color: %(sun)s; background: %(sun)s; }
.track small { display: block; font-weight: 400; font-size: 14.5px; color: %(soft)s; }
.bar { height: 10px; border-radius: 5px; background: %(page)s; overflow: hidden; margin: 2px 0 14px; } .bar div { height: 100%%; background: %(pine)s; border-radius: 5px; transition: width .4s; }
.trouble { border-left: 5px solid #c8452d; background: #fdf0ec; color: %(ink)s; padding: 14px 16px; border-radius: 8px; font-size: 16px; line-height: 1.45; } .trouble b { display: block; margin-bottom: 3px; }
.quiet { color: %(soft)s; font-size: 16px; line-height: 1.5; }
footer { display: none !important; }
"""

LOW, EXACT = "Low-end PC: small models, works almost anywhere", "Exact models from the video: Qwen3-TTS + LTX 2.3"


class Halt(Exception):
    pass


def _track(step: int, detail: str, share: float) -> str:
    rows = []
    for n, name in enumerate(pipeline.STEPS):
        state = "done" if n < step or share >= 1 else "now" if n == step else ""
        note = f"<small>{html.escape(detail)}</small>" if n == step and detail and share < 1 else ""
        rows.append(f'<li class="{state}"><i></i><span>{name}{note}</span></li>')
    return f'<div class="bar" role="progressbar" aria-valuenow="{share * 100:.0f}"><div style="width:{share * 100:.1f}%"></div></div><ul class="track">{"".join(rows)}</ul>'


def _trouble(e: Exception) -> str:
    if isinstance(e, Stop):
        return f'<div class="trouble"><b>{html.escape(e.what)}</b>{html.escape(e.fix)}</div>'
    return f'<div class="trouble"><b>Something broke that I didn\'t expect.</b>{html.escape(type(e).__name__)}: {html.escape(str(e))[:300]}<br>Try once more. If it happens again, copy this text into an issue on GitHub.</div>'


def look_at(video, language):
    """Runs as soon as a clip is uploaded, so a bad clip is caught before anything slow."""
    if not video:
        return ""
    try:
        return guide.verdict(clip.inspect(video, pipeline.LANGUAGES[language]))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return f"⚠️ I couldn't check this clip ({e}). You can still try it."


def make(video, script, setup, promised, language, captions, compare, title, camera, energy, stop):
    """Runs the pipeline in the background and keeps the page up to date."""
    news, stop["now"] = queue.Queue(), False
    order = pipeline.Order(
        video,
        script,
        "exact" if setup == EXACT else "low-end",
        promised,
        language,
        captions,
        compare,
        title or "",
        camera,
        energy,
    )

    def tell(step, detail, share):
        if stop["now"]:
            raise Halt
        news.put((step, detail, share))

    def work():
        try:
            news.put(pipeline.make(order, tell))
        except Exception as e:  # noqa: BLE001 - shown on the page
            if not isinstance(e, (Stop, Halt)):
                traceback.print_exc()
            news.put(e)

    busy = gr.update(interactive=False, value="Working..."), gr.update(visible=True)
    idle = gr.update(interactive=True, value="Make my clone"), gr.update(visible=False)
    nothing = gr.update(value=None, visible=False), gr.update(value=None, visible=False), ""
    threading.Thread(target=work, daemon=True).start()
    yield _track(0, "Starting", 0.0), *nothing, *busy
    while True:
        item = news.get()
        while not news.empty() and isinstance(item, tuple):
            item = news.get()
        if isinstance(item, tuple):
            yield _track(*item), *[gr.skip()] * 5
        elif isinstance(item, Halt):
            yield '<p class="quiet">Stopped. Change anything you like and press the button again.</p>', *nothing, *idle
            return
        elif isinstance(item, Exception):
            yield _trouble(item), *nothing, *idle
            return
        else:
            r = item.report
            summary = f"**{r['words'] - r['words not confirmed']} of {r['words']} words confirmed** by the listening check, {'all on the first take' if not r['retakes'] else f'after {r["retakes"]} retake' + 's' * (r['retakes'] > 1)}. Made in {r['minutes to make']} minutes."
            files = [str(item.video), str(item.folder / "voice.wav"), str(item.folder / "report.json")]
            yield (
                _track(4, "", 1.0),
                gr.update(value=str(item.video), visible=True),
                gr.update(value=files, visible=True),
                "\n\n".join(
                    [
                        summary,
                        *[f"⚠️ {n}" for n in item.advice],
                        "### What to do now" + guide.AFTER,
                        f"Saved in `{item.folder}`",
                    ]
                ),
                *idle,
            )
            return


def build() -> gr.Blocks:
    here = machine.look()
    with gr.Blocks(title="doppel", analytics_enabled=False) as page:
        stop = gr.State({"now": False})
        gr.HTML(
            padding=False,
            value='<div id="top"><h1 aria-label="doppel"><span>doppel</span></h1><p>Upload a short video of yourself, paste a script, and get a video of you saying it. Free, on your own computer.</p></div>',
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=6, min_width=340):
                with gr.Column(elem_classes="step"):
                    gr.HTML(padding=False, value="<h2><b>1</b>Upload a video of you talking</h2>")
                    video = gr.Video(show_label=False, sources=["upload"], height=300)
                    note = gr.Markdown()
                    with gr.Accordion("How to record a clip that works", open=False):
                        gr.Markdown(guide.RECORD)
                with gr.Column(elem_classes="step"):
                    gr.HTML(padding=False, value="<h2><b>2</b>Paste your script</h2>")
                    script = gr.Textbox(
                        show_label=False,
                        container=False,
                        lines=6,
                        placeholder="Hi! I never recorded this video. I only typed these words.",
                    )
                    length = gr.Markdown()
                    with gr.Accordion("How to write a script that sounds real", open=False):
                        gr.Markdown(guide.SCRIPT)
                with gr.Column(elem_classes="step"):
                    gr.HTML(padding=False, value="<h2><b>3</b>Choose and confirm</h2>")
                    setup = gr.Radio([LOW, EXACT], value=EXACT if here.best == "exact" else LOW, label="Models")
                    gr.Markdown(f"Your computer: {here.describe()}. {here.advice()}")
                    with gr.Accordion("Compare the two setups", open=False):
                        gr.Markdown(guide.models_table())
                    with gr.Accordion("More options", open=False):
                        captions = gr.Checkbox(True, label="Captions on the video")
                        compare = gr.Checkbox(False, label="Show my real video next to the clone for one line")
                        title = gr.Textbox(label="Big title for the first seconds (optional)", max_lines=1)
                        language = gr.Dropdown(
                            list(pipeline.LANGUAGES), value="English", label="Language of the video and the script"
                        )
                        camera = gr.Radio(["handheld", "still"], value="handheld", label="Camera (exact models only)")
                        energy = gr.Radio(
                            ["calm", "natural", "lively"], value="natural", label="Energy (exact models only)"
                        )
                    promised = gr.Checkbox(False, label=pipeline.PROMISE, elem_id="promise")
                go = gr.Button("Make my clone", elem_id="go", variant="primary")
                halt = gr.Button("Stop", elem_id="halt", variant="secondary", visible=False)
            with gr.Column(scale=5, min_width=320, elem_id="side"):
                with gr.Column(elem_classes="step"):
                    gr.HTML(padding=False, value="<h2>Your clone</h2>")
                    progress = gr.HTML(
                        padding=False,
                        value='<p class="quiet">Do steps 1, 2 and 3, then press <b>Make my clone</b>. The first time, the models download by themselves. After that it only takes a few minutes.</p>',
                    )
                    result = gr.Video(show_label=False, interactive=False, height=560, visible=False)
                    files = gr.File(label="Download", interactive=False, visible=False)
                    after = gr.Markdown()
        video.change(look_at, [video, language], note, show_progress="minimal")
        script.change(guide.length, script, length, show_progress="hidden")
        go.click(
            make,
            [video, script, setup, promised, language, captions, compare, title, camera, energy, stop],
            [progress, result, files, after, go, halt],
            concurrency_limit=1,
            show_progress="hidden",
            js="(...a) => { document.getElementById('side').scrollIntoView({ behavior: 'smooth', block: 'nearest' }); return a; }",
        )
        halt.click(lambda s: s.update(now=True), stop, None, show_progress="hidden")
    return page


def run(share: bool = False, open_browser: bool = True, port: int = 7871) -> None:
    VIDEOS.mkdir(parents=True, exist_ok=True)
    gr.set_static_paths([FONTS])
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_lg,
        font=["Archivo", "system-ui", "sans-serif"],
    )
    build().queue().launch(
        share=share,
        inbrowser=open_browser and not share,
        server_name="127.0.0.1",
        server_port=port,
        allowed_paths=[str(VIDEOS)],
        theme=theme,
        css=CSS % {**COLOURS, "fonts": FONTS.as_posix()},
        js="() => document.body.classList.remove('dark')",
        show_error=True,
    )
