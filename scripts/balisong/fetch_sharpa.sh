#!/usr/bin/env bash
# Fetch the Sharpa Wave hand models (Apache-2.0) into third_party/ (git-ignored).
# Only the wave_01 folder is checked out (the full repository is about 565 MB).
set -euo pipefail
dest="$(cd "$(dirname "$0")/../.." && pwd)/third_party/sharpa-urdf-usd-xml"
if [ -d "$dest/.git" ]; then
  git -C "$dest" pull --ff-only
else
  git clone --depth 1 --filter=blob:none --sparse https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git "$dest"
  git -C "$dest" sparse-checkout set wave_01
fi
echo "Sharpa models in $dest"
