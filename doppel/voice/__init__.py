"""The two voices. Both take the same thing: a few seconds of you, what you said in it, and the new words."""

from ..paths import Stop


def engine(setup: str, kind: str, reference, said: str, language: str, tell):
    """Open the voice cloner for a setup. Use it as a context manager; .speak(text, out, take) writes a wav."""
    if setup == "low-end":
        if language not in ("English", "Chinese"):
            raise Stop(
                f"The low-end voice model can't speak {language}.",
                "It knows English and Chinese. Use the exact models for the other languages.",
            )
        from .zipvoice import ZipVoice

        return ZipVoice(reference, said)
    from .qwen import Qwen

    return Qwen(kind, reference, said, language, tell)
