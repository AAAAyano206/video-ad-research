#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ "$#" -eq 0 ]; then
  detail="$PWD/../汽车广告演示-三色车漆细节精修/index.html"
  if [ -f "$detail" ]; then
    exec open "$detail"
  fi
  material="$PWD/../汽车广告演示-三色车漆/index.html"
  if [ -f "$material" ]; then
    exec open "$material"
  fi
  blue="$PWD/../汽车广告演示-蓝车机盖精修/index.html"
  if [ -f "$blue" ]; then
    exec open "$blue"
  fi
  paint="$PWD/../汽车广告演示-三色精修/index.html"
  if [ -f "$paint" ]; then
    exec open "$paint"
  fi
  fresh="$PWD/../汽车广告演示-新100/index.html"
  if [ -f "$fresh" ]; then
    exec open "$fresh"
  fi
  exec open "$PWD/../汽车视频广告技术验证报告.docx"
fi
if [ "$1" = "--live" ]; then
  shift
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [ -z "${H3_STUDIO_PYTHON:-}" ] && [ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" ]; then
  H3_STUDIO_PYTHON="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
fi
exec "${H3_STUDIO_PYTHON:-python3}" launcher.py "$@"
