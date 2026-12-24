#!/usr/bin/env bash
# doppel: start on a Mac or Linux with  ./start.sh
set -e
cd "$(dirname "$0")"

# Everything is kept inside this folder: Python, packages and models. Delete the folder to remove it all.
export UV_CACHE_DIR="$PWD/tools/cache" UV_PYTHON_INSTALL_DIR="$PWD/tools/python"

if command -v uv >/dev/null; then UV=uv; else UV="$PWD/tools/uv"; fi
if [ "$UV" != uv ] && [ ! -x "$UV" ]; then
  echo "Getting the installer (one time)..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/tools" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 ||
    { echo "Couldn't get the installer. Check your internet connection and run ./start.sh again."; exit 1; }
fi

[ -d .venv ] || echo "Installing (one time, a few minutes)..."
"$UV" sync --frozen --quiet || { echo "Setup didn't finish. Run ./start.sh again to continue where it stopped."; exit 1; }

echo "Starting... the page opens in your browser: http://127.0.0.1:7871   (Ctrl+C to stop)"
exec .venv/bin/python -m doppel "$@"
