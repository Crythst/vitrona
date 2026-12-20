#!/bin/sh
# Renders the realistic GPU-driven grass meadow offscreen to docs/demo_grass_headless.png.
set -eu
cd "$(dirname "$0")/.."

cargo run -p vitrona-demo --offline -- --scene grass --headless docs/demo_grass_headless.png --size 1280x720 --time 2.0 --preset 0
