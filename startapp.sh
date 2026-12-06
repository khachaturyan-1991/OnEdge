#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source ".env"
    set +a
fi

ONEDGE_BIND_ADDRESS="${ONEDGE_BIND_ADDRESS:-127.0.0.1}"
ONEDGE_PORT="${ONEDGE_PORT:-8080}"

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or not accessible." >&2
    exit 1
fi

mkdir -p results

docker compose up -d --build ui

echo "OnEdge UI is running at: http://${ONEDGE_BIND_ADDRESS}:${ONEDGE_PORT}"
# Stop with: docker compose down
