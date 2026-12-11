#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONUNBUFFERED=1
exec uv run --project "$ROOT_DIR/scripts/wechat_sync" python "$ROOT_DIR/scripts/wechat_sync/sync.py" "$@"
