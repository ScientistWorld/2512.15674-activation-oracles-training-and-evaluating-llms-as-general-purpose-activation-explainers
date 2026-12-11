#!/bin/bash
# TEMPORARY (redteam iteration): runs all redteam shortcuts/variants. Restored from git afterwards.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash redteam/run_all.sh
