#!/usr/bin/env bash
# 1-tap launcher for the offline Qwen3.5-2B Web UI on Vivo T4x 5G (Termux)
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-8080}"
URL="http://127.0.0.1:${PORT}/"

# Acquire wake lock if available so Android doesn't pause the engine
command -v termux-wake-lock >/dev/null 2>&1 && termux-wake-lock || true

# Open Chrome automatically after server binds (~1s)
(
  sleep 1.2
  if command -v termux-open-url >/dev/null 2>&1; then
    termux-open-url "$URL"
  elif command -v am >/dev/null 2>&1; then
    am start -a android.intent.action.VIEW -d "$URL" >/dev/null 2>&1 || true
  fi
) &

exec ./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --serve "$PORT"
