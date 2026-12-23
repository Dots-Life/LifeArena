#!/usr/bin/env bash
# Open-ended brief: only the universal, objective checks apply. There is no
# duration or resolution constraint to assert, because the brief is free-form
# and the creative call belongs to the human vote.
set -uo pipefail
mkdir -p /logs/verifier
output_dir=/output
# Harbor uploads collected agent artifacts under /artifacts in a separate
# verifier environment. Keep the shared-mode fallback so this test remains
# runnable by hand against a live task container.
if [ -d /artifacts/output ]; then
  output_dir=/artifacts/output
fi
creation-verify \
  --output-dir "$output_dir" \
  --report /logs/verifier/reward.json \
  --constraints @/tests/constraints.json 2>&1 | tail -60
exit 0
