#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0
# Argus as an Alpasim_garage driver (https://github.com/valeoai/Alpasim_garage, drivers/README.md's contract).
#   export ALPASIM_GARAGE=/path/to/Alpasim_garage
#   WIZARD_OVERRIDES="controller=default" bash $ALPASIM_GARAGE/run_eval.sh $PWD/alpasim/argus.sh dev
# ARGUS_MODEL: argus_dinov2_vitb14 (Argus+, default) or argus_dinov2_vits14; ARGUS_WEIGHTS: a local checkpoint
# (else the release's, from the cache: `python -m argus.hub download` once on a node with internet).
set -euo pipefail
: "${ALPASIM_GARAGE:?set ALPASIM_GARAGE to your Alpasim_garage checkout}"
type module >/dev/null 2>&1 || [ "${ALPASIM_RELOGIN:-}" = "$0" ] || ALPASIM_RELOGIN=$0 exec bash -l "$0" "$@"
HPC_ROOT=$(cd "$ALPASIM_GARAGE" && pwd)
ARGUS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$HPC_ROOT/lib/common.sh"
driver_setup

export ARGUS_MODEL=${ARGUS_MODEL:-argus_dinov2_vitb14}
export ARGUS_FLOW_STEPS=${ARGUS_FLOW_STEPS:-10}
export ARGUS_LOG=${ARGUS_LOG:-$ALPASIM_DRIVER_LOG_DIR/argus_decisions.jsonl}
export ARGUS_GIT_HASH=$(git -C "$ARGUS_ROOT" rev-parse --short HEAD 2>/dev/null || echo local)
export PYTHONPATH=$ARGUS_ROOT:$ARGUS_ROOT/alpasim${PYTHONPATH:+:$PYTHONPATH}
exec python -m argus_alpasim.driver
