#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/sim/gazebo/plugins"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release > "$SRC/build.log" 2>&1 || { cat "$SRC/build.log"; exit 1; }
cmake --build "$SRC/build" -j"$(nproc)" >> "$SRC/build.log" 2>&1 || { tail -40 "$SRC/build.log"; exit 1; }
ls -1 "$SRC/build"/lib*.so
