#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ "$#" -eq 0 ]; then
  detail="$PWD/../automotive-ad-paint-detail-demo/index.html"
  if [ -f "$detail" ]; then
    exec open "$detail"
  fi
  material="$PWD/../automotive-ad-paint-material-demo/index.html"
  if [ -f "$material" ]; then
    exec open "$material"
  fi
  blue="$PWD/../automotive-ad-blue-hood-demo/index.html"
  if [ -f "$blue" ]; then
    exec open "$blue"
  fi
  paint="$PWD/../automotive-ad-paint-retake-demo/index.html"
  if [ -f "$paint" ]; then
    exec open "$paint"
  fi
  fresh="$PWD/../automotive-ad-early100-demo/index.html"
  if [ -f "$fresh" ]; then
    exec open "$fresh"
  fi
  exec open "$PWD/../automotive-ad-research-report.docx"
fi
if [ "$1" = "--live" ]; then
  shift
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [ -z "${H3_STUDIO_PYTHON:-}" ] && [ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" ]; then
  H3_STUDIO_PYTHON="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
fi
exec "${H3_STUDIO_PYTHON:-python3}" launcher.py "$@"
