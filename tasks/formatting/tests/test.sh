#!/bin/bash
set -euo pipefail

# Run the test suite and write result to reward.txt
cd /workspace

# Run pytest on the test file
if python -m pytest tests/test_feature.py -v; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi