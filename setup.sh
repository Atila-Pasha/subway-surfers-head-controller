#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

checksum=64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
model=models/face_landmarker.task
if ! printf '%s  %s\n' "$checksum" "$model" | sha256sum --check --status; then
    mkdir -p models
    tmp=$(mktemp models/face_landmarker.XXXXXX)
    trap 'rm -f -- "$tmp"' EXIT
    curl --fail --location --silent --show-error --retry 2 -o "$tmp" \
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    printf '%s  %s\n' "$checksum" "$tmp" | sha256sum --check --status
    mv -- "$tmp" "$model"
fi
