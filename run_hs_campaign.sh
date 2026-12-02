#!/bin/bash
# Optional two-worker production campaign; does not run during analysis replay.
# See scripts/RAW_PROVENANCE.md for the two distinct program versions.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: bash run_hs_campaign.sh NEW_OUTPUT_DIRECTORY (or --check to audit archived inputs)" >&2
  exit 2
fi
exec "${PYTHON:-python3}" "$(dirname "$0")/scripts/hs_campaign.py" "$1"
