#!/usr/bin/env bash
# scripts/slurm/_preamble.sh — sourced by SLURM job scripts.
# Sets up Python environment + env vars.
#
# Override before sourcing:
#   SKIP_CUDA_CONF=1   — skip CUDA alloc config (CPU-only jobs)

set -euo pipefail

# Keep progress visible in Slurm logs without a terminal.
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

module load python/3.12
source .venv/bin/activate
set -a; source ./.env; set +a

SLURM_LOG_DIR="${GRAPHIDS_SLURM_LOG_DIR:-${GRAPHIDS_LAKE_ROOT:-experimentruns}/slurm}"
mkdir -p "$SLURM_LOG_DIR"

# Group-writable umask for shared ESS data lake
umask 002

if [[ "${SKIP_CUDA_CONF:-0}" != "1" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
    # torch.compiler.reset() only clears dynamo state, not the inductor
    # disk cache. Stale artifacts from prior jobs on shared nodes can
    # cause compilation failures. (pytorch/pytorch#172024)
    rm -rf "/tmp/torchinductor_${USER:-$LOGNAME}"
fi
