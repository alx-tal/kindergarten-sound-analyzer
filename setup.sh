#!/usr/bin/env bash
# One-time setup: Python 3.12 venv + models. Everything stays on this Mac.
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || brew install uv
command -v ffmpeg >/dev/null || brew install ffmpeg

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  "torch>=2.3" torchlibrosa panns-inference faster-whisper \
  soundfile numpy pyyaml tqdm huggingface_hub

# PANNs downloads with wget (not on macOS by default), so fetch with curl.
mkdir -p "$HOME/panns_data"
[ -s "$HOME/panns_data/class_labels_indices.csv" ] || curl -sSL --fail -o "$HOME/panns_data/class_labels_indices.csv" \
  "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
[ -s "$HOME/panns_data/Cnn14_DecisionLevelMax.pth" ] || curl -sSL --fail -o "$HOME/panns_data/Cnn14_DecisionLevelMax.pth" \
  "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"

# Hebrew Whisper model (ivrit.ai), cached by huggingface_hub.
.venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('ivrit-ai/whisper-large-v3-turbo-ct2'))"

echo "Setup complete."
