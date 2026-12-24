"""Where things live. Everything stays inside the app's own folder, so deleting the folder removes it all."""

import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("DOPPEL_HOME") or CODE.parent)
MODELS = HOME / "models"
ENGINES = HOME / "engines"
VIDEOS = HOME / "my-videos"
FONTS = CODE / "fonts"
WORKFLOWS = CODE.parent / "workflows"


class Stop(Exception):
    """A problem worth explaining to the person: what happened, then what to do about it."""

    def __init__(self, what: str, fix: str = ""):
        super().__init__(f"{what} {fix}".strip())
        self.what, self.fix = what, fix
