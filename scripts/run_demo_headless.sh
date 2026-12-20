#!/bin/sh
# Renders the default stylized Wildlands demo offscreen to docs/wilds_headless.png.
set -eu
cd "$(dirname "$0")/.."

cargo run -p vitrona-demo --offline -- --scene wilds --headless docs/wilds_headless.png --size 1280x720 --time 2.0 --preset 0
