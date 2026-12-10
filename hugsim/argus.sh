#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0
# HUGSIM_garage launcher of the Argus agent: closed_loop.py runs `bash argus.sh <cuda_id> <episode_dir>`.
#   export HUGSIM_AD_ARGUS=$PWD/hugsim/argus.sh        (closed_loop.py --ad argus finds it)
# ARGUS_PYTHON: a python with torch, timm, Pillow and numpy (default: the `python` on PATH, e.g. HUGSIM's env if it
# has timm). HUGSIM_GARAGE: the garage's root, for agents.client (default: the current directory, closed_loop.py's).
set -euo pipefail
CUDA_ID=${1:?usage: argus.sh <cuda_id> <episode_dir>}
EPISODE=${2:?usage: argus.sh <cuda_id> <episode_dir>}
ARGUS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GARAGE=${HUGSIM_GARAGE:-$PWD}
export CUDA_VISIBLE_DEVICES=$CUDA_ID
export PYTHONPATH=$ARGUS_ROOT:$GARAGE${PYTHONPATH:+:$PYTHONPATH}
exec "${ARGUS_PYTHON:-python}" "$ARGUS_ROOT/hugsim/argus_hugsim.py" "$EPISODE"
