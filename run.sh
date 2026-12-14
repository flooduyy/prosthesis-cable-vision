#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_help() {
  cat <<'EOF'
Использование:
  ./run.sh                   запустить основной анализ с настройками по умолчанию
  ./run.sh main [args...]    запустить code/main.py с аргументами
  ./run.sh capture [args...] запустить code/capture.py из .venv-camera
  ./run.sh help              показать эту справку

Примеры:
  ./run.sh
  ./run.sh main compare --data-dir data/demo/images --moments 10-12
  ./run.sh capture
EOF
}

if [[ $# -gt 0 ]]; then
  command="$1"
  shift
else
  command="main"
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ "$command" == "capture" ]]; then
    environment=".venv-camera"
  else
    environment=".venv"
  fi
  PYTHON_BIN="$ROOT_DIR/$environment/bin/python3"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
  fi
fi

case "$command" in
  help|-h|--help)
    show_help
    ;;
  capture)
    exec "$PYTHON_BIN" "$ROOT_DIR/code/capture.py" "$@"
    ;;
  main)
    exec "$PYTHON_BIN" "$ROOT_DIR/code/main.py" "$@"
    ;;
  *)
    exec "$PYTHON_BIN" "$ROOT_DIR/code/main.py" "$@"
    ;;
esac
