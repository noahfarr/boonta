#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

game="$1"
library="lib$game.so"
objects="$(mktemp -d)"
trap 'rm -rf "$objects"' EXIT

: "${JAXLIB_INCLUDE:=$(python3 -c 'import jax.ffi; print(jax.ffi.include_dir())')}"
"${CC:-gcc}" -O3 -DNDEBUG -DPLATFORM_DESKTOP -fPIC -fopenmp -fvisibility=hidden -mavx2 -mfma -w \
    -Ivendor/pufferlib -Ivendor/pufferlib/src -Ivendor/pufferlib/vendor \
    -Ivendor/raylib/include -DGAME="\"ocean/$game/$game.h\"" \
    -c pool.c -o "$objects/pool.o"
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -fPIC -fvisibility=hidden -I"$JAXLIB_INCLUDE" \
    -c ffi.cc -o "$objects/ffi.o"
"${CXX:-g++}" -shared -fopenmp "$objects/pool.o" "$objects/ffi.o" \
    vendor/raylib/lib/libraylib.a -o "$objects/$library" -lm -ldl -lpthread
mv "$objects/$library" "$library"
echo "built $(pwd)/$library"
