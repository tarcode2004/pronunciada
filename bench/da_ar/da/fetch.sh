#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
REV=70bb2e84b976b7e960aa89f1c648e09c59f894dd
export HF_HOME="$PWD/hf"
curl -fsSL "https://huggingface.co/api/datasets/google/fleurs/tree/$REV/data/da_dk/audio" -o archives.json
hf download google/fleurs --repo-type dataset --revision "$REV" --include 'data/da_dk/*' --include README.md --local-dir raw
python prepare.py
python verify.py
