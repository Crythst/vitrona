#!/bin/sh
# Renders the procedural 3D showcase demo offscreen to docs/demo_headless.png.
set -eu
cd "$(dirname "$0")/.."

cargo run -p vitrona-demo --offline -- --scene showcase --headless docs/demo_headless.png --size 1280x720 --time 4.0 --preset 2
