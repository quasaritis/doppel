import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from doppel import clip, face, finish, listen, machine, media, models, pipeline, record, words
from doppel.paths import Stop
from doppel.video import edtalk, ltx, ltx_comfy

RATE = record.RATE


def tone(seconds, hz=180):
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


# ------------------------------------------------------------------ the clip
def test_reference_is_a_whole_phrase_between_pauses():
    said = (
        [("Um,", 0.0, 0.3), ("so", 0.35, 0.5)]
        + [
            (w, 1.5 + i * 0.4, 1.85 + i * 0.4)
            for i, w in enumerate("this is a clean sentence with no big gaps inside it okay.".split())
        ]
        + [("Bye", 9.0, 9.2)]
    )
    a, b, text = clip.best_part(said)
    assert a == 1.5 and text.startswith("this is a clean") and text.endswith("okay.")


@pytest.mark.parametrize("w, h, cx", [(1920, 1080, 300), (1080, 1920, 540), (1080, 2400, 500), (640, 480, 600)])
def test_crop_is_upright_and_inside_the_picture(w, h, cx):
    x, y, cw, ch = clip._crop(w, h, cx, h * 0.4)
    assert 0 <= x and x + cw <= w and 0 <= y and y + ch <= h
    assert abs(cw / ch - 9 / 16) < 0.01 and cw % 2 == ch % 2 == 0


def test_phone_video_lying_on_its_side_and_hdr_are_understood(tmp_path):
    media.run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-shortest",
        tmp_path / "flat.mp4",
    )
    media.run("-display_rotation", "90", "-i", tmp_path / "flat.mp4", "-c", "copy", tmp_path / "side.mp4")
    a = media.info(tmp_path / "side.mp4")
    assert (a.width, a.height, a.has_sound, a.hdr) == (360, 640, True, False)
    media.run(
        "-f",
        "lavfi",
        "-i",
        "color=c=0xb04030:size=320x568:rate=25:duration=0.4",
        "-vf",
        "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv",
        "-c:v",
        "libx265",
        "-x265-params",
        "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
        tmp_path / "hdr.mp4",
    )
    assert media.info(tmp_path / "hdr.mp4").hdr
    out = next(media.frames(tmp_path / "hdr.mp4", 320, 568, 25, media.FROM_HDR))[200, 160].astype(int)
    assert out[0] > out[1] + 40 and out[0] > out[2] + 40, f"red turned into {out}"


# ------------------------------------------------------------------ the voice check
class Clumsy:
    """A pretend voice that swallows the last word on its first two takes."""

    def __init__(self):
        self.takes = []

    def speak(self, text, out, take):
        self.takes.append(take)
        self.now = text if take >= 2 else text.rsplit(" ", 1)[0]
        media.save_wav(out, np.concatenate([np.zeros(4800), tone(1.5), np.zeros(4800)]).astype(np.float32), RATE)


def test_garbled_endings_are_recorded_again(tmp_path, monkeypatch):
    voice = Clumsy()
    monkeypatch.setattr(
        listen, "words", lambda x, code: [(w, i * 0.2, i * 0.2 + 0.18) for i, w in enumerate(voice.now.split())]
    )
    monkeypatch.setattr(listen, "voiceprint", lambda x: np.array([1.0, 0.0]))
    done = record.record(
        words.cut("Every single word was checked by the computer."),
        voice,
        np.array([1.0, 0.0]),
        tmp_path,
        "en",
        lambda *a: None,
    )
    assert voice.takes == [0, 1, 2] and done.report()["words not confirmed"] == 0 and done.report()["retakes"] == 2


def test_the_best_take_is_kept_when_none_is_perfect(tmp_path, monkeypatch):
    said = iter(["", "one two", "one two three", "one", "one two", ""])
    monkeypatch.setattr(
        listen, "words", lambda x, code: [(w, i * 0.2, i * 0.2 + 0.18) for i, w in enumerate(next(said).split())]
    )
    monkeypatch.setattr(listen, "voiceprint", lambda x: np.array([1.0]))
    done = record.record(
        [words.Line("one two three four.".split())], Clumsy(), np.array([1.0]), tmp_path, "en", lambda *a: None
    )
    assert done.takes[0].heard == "one two three" and done.takes[0].number == record.TRIES


# ------------------------------------------------------------------ the exact picture
def fake_voice(tmp_path, lengths=(2.0, 3.1, 1.2)):
    lines, starts, ends, at = [], [], [], 0.25
    for n in lengths:
        lines.append(words.Line(["word"] * 4))
        starts.append(at), ends.append(at + n)
        at += n + record.GAP
    file = media.save_wav(tmp_path / "v.wav", tone(at + 0.3), RATE)
    return record.Voice(file, at + 0.3, lines, starts, ends, [[(s, e)] * 4 for s, e in zip(starts, ends)], [])


def test_shots_cover_the_whole_voice_and_never_cut_a_word(tmp_path):
    v = fake_voice(tmp_path)
    shots = ltx.plan(v, [Path("a.png"), Path("b.png")], tmp_path / "shots")
    assert sum(s.frames for s in shots) == round(v.seconds * ltx.FPS)
    for s in shots:
        assert s.length % 8 == 1 and s.length >= s.frames + 3
        assert abs(media.info(s.sound).seconds - s.length / ltx.FPS) < 0.02


def test_a_photo_that_only_zooms_is_not_a_talking_shot(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "find", lambda picture: [((0, 0, 1, 1), face.SQUARE * 0.9 + 40)])
    monkeypatch.setattr(face, "undressed", lambda picture: 0.0)

    def shot(name, talks, grows):
        rng = np.random.default_rng(1)
        skin = cv2.GaussianBlur(rng.integers(0, 255, (960, 540, 3), np.uint8), (0, 0), 9)
        skin = cv2.normalize(skin, None, 90, 170, cv2.NORM_MINMAX)
        with media.Writer(tmp_path / name, 540, 960, 25) as film:
            for k in range(50):
                picture = skin.copy()
                gap = 4 + round(18 * abs(np.sin(k / 3))) if talks else 6
                cv2.ellipse(picture, (271, 374), (40, gap), 0, 0, 360, (40, 15, 15), -1)
                zoom = cv2.getRotationMatrix2D((271, 323), 0, 1 + k * 0.001 * grows)
                film.add(cv2.warpAffine(picture, zoom, (540, 960), borderMode=cv2.BORDER_REFLECT))
        return tmp_path / name

    assert ltx.look(shot("talks.mp4", talks=True, grows=False)) == ""
    assert ltx.look(shot("talks-closer.mp4", talks=True, grows=True)) == ""
    assert ltx.look(shot("photo.mp4", talks=False, grows=False)) == "the mouth hardly moves"
    assert ltx.look(shot("photo-closer.mp4", talks=False, grows=True)) == "the mouth hardly moves"


def test_the_scene_is_not_something_a_person_can_type():
    asked = {ltx.prompt(c, e) for c in ltx.CAMERA for e in ltx.ENERGY}
    assert len(asked) == 6 and all("same clothes" in p and "same background" in p for p in asked)
    with pytest.raises(KeyError):
        ltx.prompt("on a beach", "natural")


def test_workflow_is_wired_up():
    shot = ltx.Shot(1, Path("still-1.png"), Path("shot-01.wav"), 118, 121, 7, Path("shot-01.mp4"))
    steps = ltx_comfy.recipe(shot, ltx.prompt(), 15, "s.png", "v.wav")
    for name, step in steps.items():
        for value in step["inputs"].values():
            if isinstance(value, list):
                assert value[0] in steps, f"{name} is connected to {value[0]}, which doesn't exist"
    assert steps["blank"]["inputs"]["length"] == 121 and steps["ltx"]["inputs"]["unet_name"].endswith("Q4_K_M.gguf")
    w, h = steps["fit"]["inputs"]["width"], steps["fit"]["inputs"]["height"]
    assert w % 64 == h % 64 == 0 and steps["blank"]["inputs"]["width"] * 2 == w


@pytest.mark.parametrize("vram, quality", [(24, "Q6_K"), (15, "Q4_K_M"), (12, "Q3_K_M")])
def test_model_size_follows_the_card(vram, quality):
    assert quality in models.ltx_file(vram)


# ------------------------------------------------------------------ Qwen3-TTS worker, with stand-in libraries
def test_qwen_worker_speaks_the_agreed_language(tmp_path):
    (tmp_path / "torch.py").write_text(
        "import contextlib\nbfloat16=float32=0\ndef manual_seed(s): pass\ninference_mode=contextlib.nullcontext\nclass cuda:\n is_available=staticmethod(lambda: False)\n"
    )
    (tmp_path / "qwen_tts.py").write_text(
        "import numpy as np\nprint('noise from a library')\nclass Qwen3TTSModel:\n @classmethod\n def from_pretrained(c,p,device_map,dtype): return c()\n"
        " def create_voice_clone_prompt(s,ref_audio,ref_text): return [ref_text]\n"
        " def generate_voice_clone(s,text,language,voice_clone_prompt,max_new_tokens):\n  assert voice_clone_prompt==['hi'] and language=='English'\n  if text=='boom': raise ValueError('no luck')\n  return [np.zeros(2400)],24000\n"
    )
    import os

    p = subprocess.Popen(
        [sys.executable, str(Path(pipeline.__file__).parent / "voice" / "qwen_worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    talk = [
        {"backend": "nvidia", "model": "m", "reference": "r.wav", "said": "hi", "language": "English"},
        {"text": "hello", "out": str(tmp_path / "a.wav"), "seed": 1},
        {"text": "boom", "out": "x", "seed": 1},
    ]
    out, _ = p.communicate("\n".join(map(json.dumps, talk)) + "\n", timeout=60)
    answers = [json.loads(x[2:]) for x in out.splitlines() if x.startswith("@@")]
    assert answers[0] == {"ready": True} and "done" in answers[1] and "no luck" in answers[2]["error"]
    assert abs(media.info(tmp_path / "a.wav").seconds - 0.1) < 0.01


# ------------------------------------------------------------------ downloads
def test_an_interrupted_download_continues(tmp_path, monkeypatch):
    body, asked = bytes(range(256)) * 9000, []

    class Flaky(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0])
            asked.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start : start + 1_000_000])  # the line drops after 1 MB

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(models, "MODELS", tmp_path)
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    import hashlib

    f = models.File(
        "x/file.bin", f"http://127.0.0.1:{server.server_port}/f", len(body), hashlib.sha256(body).hexdigest()
    )
    models.fetch([f])
    server.shutdown()
    assert (tmp_path / "x/file.bin").read_bytes() == body and asked == [0, 1_000_000, 2_000_000]


def test_the_two_setups_do_not_share_voice_or_picture_models():
    low = {f.path for g in ("zipvoice", "edtalk") for f in models.wanted("low-end")[g]}
    exact = {f.path for files in models.wanted("exact", "nvidia", 16).values() for f in files}
    assert (
        not low & exact and any("Qwen3-TTS-12Hz-1.7B-Base" in p for p in exact) and any("ltx-2.3" in p for p in exact)
    )


# ------------------------------------------------------------------ the whole exact route, with stand-ins for the big models
def test_exact_route_from_upload_to_finished_video(tmp_path, monkeypatch):
    from doppel import engines, voice

    media.run("-f", "lavfi", "-i", "color=c=0x507060:size=1080x1920:rate=25:duration=2", tmp_path / "you.mp4")
    still = media.save_picture(tmp_path / "still.png", np.full((1920, 1080, 3), 120, np.uint8))
    filmed = []

    class Voice:
        name = "Qwen3-TTS 1.7B"
        __enter__, __exit__ = lambda s: s, lambda s, *a: None

        def speak(self, text, out, take):
            self.now = text
            media.save_wav(out, tone(len(text.split()) * 0.3), RATE)

    class Studio:
        __enter__, __exit__ = lambda s: s, lambda s, *a: None

        def __init__(self, tell):
            pass

        def film(self, shot, words):
            filmed.append((shot.number, shot.seed, words))
            with media.Writer(shot.out, 576, 1024, 25) as f:
                for _ in range(shot.length):
                    f.add(np.full((1024, 576, 3), 40 * shot.number, np.uint8))

    speaker, faults = Voice(), iter(["the mouth hardly moves", "", "", *["the face got lost"] * 3])
    monkeypatch.setattr(machine, "look", lambda: machine.Machine("Google Colab", "", 12.7, "Tesla T4", 15.0, False))
    monkeypatch.setattr(engines, "install", lambda kind, tell: None)
    monkeypatch.setattr(models, "fetch", lambda files, tell=None: None)
    monkeypatch.setattr(clip, "inspect", lambda path, code: clip.Report([(clip.GOOD, "ok", "")]))
    monkeypatch.setattr(
        clip, "prepare", lambda *a: clip.You(tmp_path / "you.mp4", still, "hi", np.array([1.0]), [still])
    )
    monkeypatch.setattr(voice, "engine", lambda *a: speaker)
    monkeypatch.setattr(
        listen, "words", lambda x, code: [(w, i * 0.3, i * 0.3 + 0.28) for i, w in enumerate(speaker.now.split())]
    )
    monkeypatch.setattr(listen, "voiceprint", lambda x: np.array([1.0]))
    monkeypatch.setattr(ltx_comfy, "Comfy", Studio)
    monkeypatch.setattr(ltx, "look", lambda path: next(faults))
    monkeypatch.setattr(finish, "_face", lambda p: (540, 800, 500, 1100))

    news = []
    done = pipeline.make(
        pipeline.Order(
            "me.mp4",
            "This is the first line. Here comes the second one. And this is the last.",
            "exact",
            True,
            compare=True,
            folder=tmp_path / "out",
        ),
        lambda *a: news.append(a),
    )
    about = media.info(done.video)
    assert (about.width, about.height, about.has_sound) == (1080, 1920, True) and abs(
        about.seconds - done.report["video seconds"]
    ) < 0.15
    assert [f[0] for f in filmed] == [1, 1, 2, 3, 3, 3], "shot 1 was bad once, shot 3 every time"
    assert done.report["shots to look at"] == {"3": "the face got lost"}
    assert any("the face got lost" in note for note in done.advice), "the person has to be told about a bad shot"
    assert filmed[0][1] != filmed[1][1] and len({f[2] for f in filmed}) == 1
    assert "Q4_K_M" in done.report["picture model"] and done.report["words not confirmed"] == 0
    shares = [n[2] for n in news]
    assert shares == sorted(shares) and shares[-1] == 1.0, "the progress bar must never go back"


# ------------------------------------------------------------------ rules
def test_nothing_starts_without_a_yes():
    for order, missing in (
        (pipeline.Order("", "hi", promised=True), "video"),
        (pipeline.Order("a.mp4", " ", promised=True), "script"),
        (pipeline.Order("a.mp4", "hi"), "tick"),
    ):
        with pytest.raises(Stop) as e:
            pipeline.check(order)
        assert missing in str(e.value).lower()


def test_hindi_is_refused_with_a_reason():
    with pytest.raises(Stop, match="Hindi"):
        pipeline.check(pipeline.Order("a.mp4", "नमस्ते दोस्तों", promised=True))


@pytest.mark.parametrize(
    "ram, vram, apple, best, kind",
    [
        (16, 6, False, "low-end", ""),
        (32, 24, False, "exact", "nvidia"),
        (12.7, 15, False, "exact", "nvidia"),
        (32, 12, False, "low-end", "nvidia"),
        (36, 0, True, "exact", "mac"),
        (16, 0, True, "low-end", "mac"),
        (8, 0, True, "low-end", ""),
    ],
)
def test_the_right_setup_is_suggested(ram, vram, apple, best, kind):
    m = machine.Machine("Any", "chip", ram, "card" if vram else "", vram, apple)
    assert (m.best, m.kind) == (best, kind) and m.advice()


# ------------------------------------------------------------------ the edit
def test_lips_follow_the_sound_window():
    x = np.zeros(16000, np.float32)
    x[8000:9600] = 0.5 * np.sin(np.arange(1600) * 0.2)
    ears = edtalk.hearing(x, 25)
    assert ears.shape == (25, 1, 80, 16) and ears.min() == -4
    assert ears[12].max() > 0 > ears[2].max()


def test_order_never_jumps():
    o = edtalk._order(10, 14, 12)
    assert o == [10, 11, 12, 13, 14, 13, 12, 11, 10, 11, 12, 13] and all(abs(a - b) == 1 for a, b in zip(o, o[1:]))


def test_captions_show_every_word_once(tmp_path):
    v = fake_voice(tmp_path, (2.0,))
    v.lines = [words.Line("It costs ₹1,299 a month, and it works.".split())]
    v.times = [[(0.25 + i * 0.1, 0.33 + i * 0.1) for i in range(len(v.lines[0].owner))]]
    shown = finish.cards(v)
    assert [w[0] for _, _, g in shown for w in g] == v.lines[0].show
    assert all(a < b for a, b, _ in shown) and all(shown[i][1] <= shown[i + 1][0] + 0.05 for i in range(len(shown) - 1))


def test_finished_video_has_size_sound_level_and_tag(tmp_path, monkeypatch):
    v = fake_voice(tmp_path, (1.2,))
    v.takes = []
    with media.Writer(tmp_path / "p.mp4", 540, 960, 25) as film:
        for _ in range(60):
            film.add(np.full((960, 540, 3), 90, np.uint8))
    monkeypatch.setattr(finish, "_face", lambda p: (540, 800, 500, 1100))
    out = finish.finish(tmp_path / "p.mp4", v, None, tmp_path / "clone.mp4", title="Hello")
    about = media.info(out)
    assert (about.width, about.height, about.has_sound) == (1080, 1920, True) and abs(about.seconds - v.seconds) < 0.1
    assert abs(media.loudness(out) + 14) < 1.5
    first = next(media.frames(out, 1080, 1920, 25, start=1.0))
    assert np.abs(first[255:320, 60:220].reshape(-1, 3).astype(int) - np.array(finish.SUN)).sum(1).min() < 60, (
        "the AI tag is missing"
    )
