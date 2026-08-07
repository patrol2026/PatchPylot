#!/usr/bin/env bash

set -uo pipefail

java_status=0
javascript_status=0

echo "===== Starting Java full matrix ====="
bash scripts/run_java_matrix.sh || java_status=$?

echo "===== Java matrix finished; starting JavaScript full matrix ====="
bash scripts/run_javascript_matrix.sh || javascript_status=$?

echo "Java status: $java_status"
echo "JavaScript status: $javascript_status"

if [[ "$java_status" -ne 0 || "$javascript_status" -ne 0 ]]; then
  exit 1
fi
