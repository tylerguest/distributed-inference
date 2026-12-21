#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <range-index> [node options]" >&2
  echo "Example: $0 1" >&2
  exit 2
fi

range_index="$1"
shift
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
tinygrad_dir="${root%/*}/tinygrad"
venv="$root/.venv"
lock="$root/tinygrad.lock"

if ! command -v git >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  echo "Pool nodes need git and Python 3.11+ installed." >&2
  exit 1
fi

read_lock() {
  awk -F= -v wanted="$1" '$1 == wanted { print substr($0, index($0, "=") + 1); exit }' "$lock"
}

tinygrad_repo="$(read_lock repository)"
tinygrad_branch="$(read_lock branch)"
tinygrad_commit="$(read_lock commit)"
if [[ -z "$tinygrad_repo" || -z "$tinygrad_branch" || -z "$tinygrad_commit" ]]; then
  echo "Could not read the tinygrad pin from $lock" >&2
  exit 1
fi

if [[ ! -d "$tinygrad_dir/.git" ]]; then
  if [[ -e "$tinygrad_dir" ]]; then
    echo "Expected tinygrad checkout at $tinygrad_dir; that path already exists." >&2
    exit 1
  fi
  echo "Fetching Pool's pinned tinygrad..."
  git clone --quiet "$tinygrad_repo" "$tinygrad_dir"
fi

if [[ "$(git -C "$tinygrad_dir" remote get-url origin)" != "$tinygrad_repo" ]]; then
  echo "The sibling tinygrad checkout has a different origin: $tinygrad_dir" >&2
  exit 1
fi
if [[ "$(git -C "$tinygrad_dir" rev-parse HEAD)" != "$tinygrad_commit" ]]; then
  if [[ -n "$(git -C "$tinygrad_dir" status --porcelain)" ]]; then
    echo "The tinygrad checkout has local changes; refusing to switch its revision." >&2
    exit 1
  fi
  echo "Selecting tinygrad's pinned revision..."
  git -C "$tinygrad_dir" fetch --quiet origin "$tinygrad_branch"
  git -C "$tinygrad_dir" checkout --quiet --detach "$tinygrad_commit"
fi

if [[ ! -x "$venv/bin/python" ]]; then
  echo "Creating Pool's Python environment..."
  python3 -m venv "$venv"
fi

python_version="$("$venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$("$venv/bin/python" -c 'import sys; print(int(sys.version_info >= (3, 11)))')" != 1 ]]; then
  echo "Pool needs Python 3.11 or newer; found $python_version." >&2
  exit 1
fi

model="$HOME/.cache/tinygrad/downloads/9bcac924d50f72942037584b89923d33"
if [[ ! -f "$model" ]]; then
  echo "Downloading and checking SmolLM2 (first run only)..."
  "$venv/bin/python" "$root/scripts/probe_model.py" --device CPU --prefill-tokens 1 --decode-tokens 1
fi

case "$range_index" in
  0) node_id="node-a" ;;
  1) node_id="node-b" ;;
  *) node_id="node-$range_index" ;;
esac
node_args=(--node-id "$node_id")
tls_dir="$root/.node-certs"
if [[ -f "$tls_dir/pool-ca.crt" && -f "$tls_dir/node.crt" && -f "$tls_dir/node.key" ]]; then
  node_args+=(--host 0.0.0.0 --tls-ca "$tls_dir/pool-ca.crt" --tls-cert "$tls_dir/node.crt" --tls-key "$tls_dir/node.key")
  echo "Starting LAN node with mutual TLS."
else
  echo "No LAN certificate bundle found; starting on this computer only."
fi

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$venv/bin/python" -u -m pool.node serve --range-index "$range_index" "${node_args[@]}" "$@"
