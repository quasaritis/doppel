#!/usr/bin/env bash
# Everything the Colab notebook does, in one place. Installs the exact models and opens the page with a web link.
set -e
cd "$(dirname "$0")"

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo
  echo "  STOP: this notebook has no graphics card yet."
  echo "  In the Colab menu: Runtime > Change runtime type > T4 GPU > Save. Then press the play button again."
  exit 1
fi

echo "1 of 3  Installing the app..."
command -v uv >/dev/null || pip install -q uv
export UV_CACHE_DIR="$PWD/tools/cache" UV_PYTHON_INSTALL_DIR="$PWD/tools/python"
uv sync --frozen --quiet

echo "2 of 3  Getting the exact models: Qwen3-TTS and LTX 2.3. About 33 GB, only for this session..."
.venv/bin/python -m doppel setup --exact

echo "3 of 3  Opening the page. Click the link that ends in gradio.live:"
exec .venv/bin/python -m doppel --share --no-browser
