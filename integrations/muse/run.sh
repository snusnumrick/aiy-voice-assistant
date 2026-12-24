#!/usr/bin/env bash
# Limit the fresh trust bundle to this process; do not change host CA settings.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
BUNDLE="$PWD/.deps/certifi/cacert.pem"
"$PYTHON" - "$BUNDLE" <<'PY'
import hashlib, pathlib, sys
bundle = pathlib.Path(sys.argv[1])
expected = 'bb92c6ac31c92f4f553bffd6bf093db02c858c23e111b0b4df9bafa3fdbe00d1'
if not bundle.is_file() or hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
    sys.exit('Pinned CA bundle missing or modified; run bootstrap.sh first.')
PY
EMPTY_CA_DIR=$(mktemp -d "${TMPDIR:-/tmp}/muse-ca-dir.XXXXXXXX")
trap 'rmdir "$EMPTY_CA_DIR"' EXIT
# The SDK checks these same default OpenSSL locations; SSL hostname and chain
# verification stay enabled. No old hash-directory roots can enter this process.
SSL_CERT_FILE="$BUNDLE" SSL_CERT_DIR="$EMPTY_CA_DIR" "$PYTHON" poc.py "$@"
