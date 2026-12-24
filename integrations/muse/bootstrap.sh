#!/usr/bin/env bash
# Install only universal pure-Python dependencies, into this experiment.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys, cryptography; assert sys.version_info >= (3, 9); print("Python", sys.version.split()[0], "cryptography", cryptography.__version__)'
"$PYTHON" -m pip install --disable-pip-version-check --target .deps --no-deps --upgrade --only-binary=:all: --platform any --require-hashes -r websocket-requirement.txt
PYTHON="$PYTHON" ./run.sh doctor
PYTHON="$PYTHON" ./run.sh selftest
