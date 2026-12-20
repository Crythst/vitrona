#!/bin/sh
# Recompiles all GLSL shaders into SPIR-V (checked into shaders/bin so that
# building Vitrona itself does not require glslc).
set -eu
cd "$(dirname "$0")"
mkdir -p bin
for pair in scene.vert scene.frag gui.vert gui.frag shadow.vert shadow.frag sky.vert sky.frag scene_gpu.vert scene_gpu.frag shadow_gpu.vert shadow_gpu.frag cull_objects.comp grass_generate.comp grass_finalize.comp; do
    name=${pair%.*}
    stage=${pair#*.}
    glslc -fshader-stage="$stage" --target-env=vulkan1.1 -O "src/$pair" -o "bin/$name.$stage.spv"
done
echo "Compiled shaders:"
ls -l bin
