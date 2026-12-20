#!/bin/sh
# Recompiles GLSL sources in vitrona/shaders/src into SPIR-V in vitrona/shaders/bin.
# Requires glslc (shaderc). The compiled .spv files are checked in.
set -eu
cd "$(dirname "$0")/.."
exec ./vitrona/shaders/compile.sh
