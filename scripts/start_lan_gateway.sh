#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <node-b-lan-ip>" >&2
  echo "Example: $0 192.168.4.37" >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
route_file="$root/.node-certs/lan-route.json"
gateway_port="${POOL_GATEWAY_PORT:-8002}"

if [[ ! -x "$root/.venv/bin/python" ]]; then
  echo "Run ./scripts/start_node.sh 0 once to prepare the gateway computer first." >&2
  exit 1
fi

mkdir -p "$root/.node-certs"
python3 - "$root/manifests/smollm2-135m-instruct-q8_0.json" "$route_file" "$1" <<'PY'
import hashlib
import json
import socket
import sys
from pathlib import Path

manifest_path, route_path, node_b_ip = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
  connection.connect((node_b_ip, 8765))
  gateway_ip = connection.getsockname()[0]
finally:
  connection.close()
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
route = {
  "manifest_digest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
  "nodes": [
    {"range_id": "first", "node_id": "node-a", "host": gateway_ip, "port": 8765},
    {"range_id": "final", "node_id": "node-b", "host": node_b_ip, "port": 8765},
  ],
}
route_path.write_text(json.dumps(route, indent=2) + "\n", encoding="utf-8")
print(f"Gateway route: node-a at {gateway_ip}:8765 → node-b at {node_b_ip}:8765")
PY

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
echo "Dashboard: http://127.0.0.1:$gateway_port/"
exec "$root/.venv/bin/python" -u -m pool.gateway --host 127.0.0.1 --port "$gateway_port" \
  --route-config "$route_file" --allow-insecure-lan
