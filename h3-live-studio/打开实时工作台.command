#!/bin/sh
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
exec "${H3_STUDIO_PYTHON:-python3}" launcher.py "$@"
