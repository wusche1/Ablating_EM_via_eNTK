#!/bin/bash
# Regenerates every figure of the post from the committed results: extract_data.py (stdlib) writes data.json,
# generate_png.py renders the HTML canvas page with headless Chromium (playwright) into the PNG.
set -e
cd "$(dirname "$0")"
for f in */extract_data.py; do python3 "$f"; done
for f in */generate_png.py; do env -u UV_PROJECT_ENVIRONMENT uv run --script "$f"; done
