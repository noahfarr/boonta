#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

pin="64e45702080a4fd60873ba0fbd0de6f08a16520b"
raylib="raylib-5.5_linux_amd64"

rm -rf vendor
git init --quiet vendor/pufferlib
git -C vendor/pufferlib fetch --quiet --depth 1 --filter=blob:none \
    https://github.com/PufferAI/PufferLib.git "$pin"
git -C vendor/pufferlib sparse-checkout set src ocean config vendor
git -C vendor/pufferlib checkout --quiet FETCH_HEAD
curl -sSfL "https://github.com/raysan5/raylib/releases/download/5.5/$raylib.tar.gz" \
    | tar xz -C vendor
mv "vendor/$raylib" vendor/raylib
echo "pinned $pin"
