#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_ROOT="${KATAGO_SERVER_ROOT:-$REPO_ROOT/../katago-server}"
COMPOSE_FILE="${KATAGO_SERVER_COMPOSE_FILE:-$SERVER_ROOT/local.yml}"

if [[ ! -f "$COMPOSE_FILE" ]]; then
  echo "Docker Compose file not found: $COMPOSE_FILE" >&2
  exit 2
fi

cd "$SERVER_ROOT"
sudo docker compose -f "$COMPOSE_FILE" up -d "$@"
sudo docker compose -f "$COMPOSE_FILE" ps
