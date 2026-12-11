#!/bin/bash
# Reference: the stored reference checkpoint, predictions regenerated, plus the large fresh eval.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"
run_variant variant_reference_stored "" "" SKIP
