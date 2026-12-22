#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <range-index> [--gpu [--gpu-contribution-mib MIB] | --device DEVICE] [node options]" >&2
  echo "Example: $0 1 --gpu --gpu-contribution-mib 1024" >&2
  exit 2
fi

range_index="$1"
shift
gpu_requested=0
device_requested=0
seed_from_requested=0
custom_model_path=0
node_options=()
while (($#)); do
  case "$1" in
    --gpu)
      gpu_requested=1
      shift
      ;;
    --device)
      if (($# < 2)); then
        echo "--device needs a tinygrad device name, such as CUDA:PTX." >&2
        exit 2
      fi
      device_requested=1
      node_options+=("$1" "$2")
      shift 2
      ;;
    --device=*)
      device_requested=1
      node_options+=("$1")
      shift
      ;;
    --gguf)
      if (($# < 2)); then
        echo "--gguf needs a model file path." >&2
        exit 2
      fi
      model_path_requested="$2"
      custom_model_path=1
      node_options+=("$1" "$2")
      shift 2
      ;;
    --gguf=*)
      model_path_requested="${1#*=}"
      custom_model_path=1
      node_options+=("$1")
      shift
      ;;
    --seed-from)
      if (($# < 2)); then
        echo "--seed-from needs a seed peer address, such as 192.168.1.5:8766." >&2
        exit 2
      fi
      seed_from_requested=1
      node_options+=("$1" "$2")
      shift 2
      ;;
    --seed-from=*)
      seed_from_requested=1
      node_options+=("$1")
      shift
      ;;
    *)
      node_options+=("$1")
      shift
      ;;
  esac
done

if ((gpu_requested && device_requested)); then
  echo "Choose either --gpu or --device, not both." >&2
  exit 2
fi
if ((gpu_requested)); then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "--gpu needs a working NVIDIA driver and nvidia-smi on this computer." >&2
    exit 1
  fi
  node_options+=(--device CUDA:PTX)
fi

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

if [[ "$(git -C "$tinygrad_dir" rev-parse HEAD)" != "$tinygrad_commit" ]]; then
  if [[ -n "$(git -C "$tinygrad_dir" status --porcelain)" ]]; then
    echo "The tinygrad checkout has local changes; refusing to switch its revision." >&2
    exit 1
  fi
  echo "Selecting tinygrad's pinned revision..."
  git -C "$tinygrad_dir" fetch --quiet "$tinygrad_repo" "$tinygrad_branch"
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

if [[ ! -x "$venv/bin/pool" ]] || ! "$venv/bin/python" -c \
  'from pathlib import Path; import pool, sys; sys.exit(Path(pool.__file__).resolve() != Path(sys.argv[1]).resolve())' \
  "$root/src/pool/__init__.py"; then
  echo "Installing the local Pool CLI..."
  "$venv/bin/python" -m pip install --editable "$root"
fi

model="${model_path_requested:-$HOME/.cache/tinygrad/downloads/9bcac924d50f72942037584b89923d33}"
if [[ ! -f "$model" ]]; then
  if ((seed_from_requested)); then
    echo "The node will fetch and verify SmolLM2 from its configured seed peer."
  elif ((custom_model_path)); then
    echo "The requested model file is missing. Provide --seed-from or download it to: $model" >&2
    exit 1
  else
    echo "Downloading and checking SmolLM2 (first run only)..."
    "$venv/bin/python" "$root/scripts/probe_model.py" --device CPU --prefill-tokens 1 --decode-tokens 1
  fi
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
  lan_ip="$(ip -o -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i == "src") {print $(i + 1); exit}}')"
  if [[ -z "$lan_ip" ]]; then
    lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  fi
  if [[ -z "$lan_ip" ]]; then
    echo "Could not find this computer's LAN IP. Pass a network address with --host." >&2
    exit 1
  fi
  node_args+=(--host "$lan_ip" --allow-insecure-lan)
  echo "Starting an unencrypted LAN node for development; use only on a trusted network."
  echo "LAN address: $lan_ip (port 8765 unless overridden)."
fi

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$venv/bin/pool" node start --range-index "$range_index" "${node_args[@]}" "${node_options[@]}"
