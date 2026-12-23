#!/bin/sh
# Compile engine.c en WebAssembly (il faut clang + lld).
cd "$(dirname "$0")" || exit 1
clang --target=wasm32 -O3 -msimd128 -ffast-math -nostdlib -ffreestanding -fno-builtin-memset -fno-builtin-memcpy \
  -Wl,--no-entry -Wl,--strip-all -o engine.wasm engine.c && ls -l engine.wasm
