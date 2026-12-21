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
gateway_ip="$(python3 - "$1" <<'PY'
import socket
import sys

connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
  connection.connect((sys.argv[1], 8765))
  print(connection.getsockname()[0])
finally:
  connection.close()
PY
)"
python3 - "$root/manifests/smollm2-135m-instruct-q8_0.json" "$route_file" "$1" "$gateway_ip" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_path, route_path, node_b_ip, gateway_ip = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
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
echo "Local dashboard: http://127.0.0.1:$gateway_port/"
echo "LAN dashboard: http://$gateway_ip:$gateway_port/"
exec "$root/.venv/bin/python" -u -m pool.gateway --host 0.0.0.0 --port "$gateway_port" \
  --route-config "$route_file" --allow-insecure-lan
