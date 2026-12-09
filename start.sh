#!/usr/bin/env bash
# Serve the 3D horse demo locally — module scripts and .glb loading
# require HTTP, they are blocked on file:// URLs.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8000}"
echo "🐴  Serving the horse demo at http://localhost:${PORT}"
echo "    (press Ctrl+C to stop)"
exec python3 -m http.server "$PORT" --bind 0.0.0.0