#!/usr/bin/env bash
set -euo pipefail

if (($# == 0)); then
  echo "Usage: $0 <range-index> [node options]" >&2
  echo "Example: $0 1 --gpu --gpu-contribution-mib 1024" >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
state_dir="$HOME/.local/share/pool-node"
unit_dir="$HOME/.config/systemd/user"
runner="$state_dir/run-node.sh"
unit="$unit_dir/pool-node.service"
mkdir -p "$state_dir" "$unit_dir"

{
  printf '#!/usr/bin/env bash\nset -euo pipefail\nexec'
  printf ' %q' "$root/scripts/start_node.sh" "$@"
  printf '\n'
} > "$runner"
chmod 700 "$runner"

cat > "$unit" <<'UNIT'
[Unit]
Description=Pool inference node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/bin/bash %h/.local/share/pool-node/run-node.sh
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
UNIT

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "Could not reach this user's systemd manager. Log in to the desktop or enable user lingering, then retry." >&2
  exit 1
fi

systemctl --user daemon-reload
systemctl --user enable --now pool-node.service
systemctl --user --no-pager --full status pool-node.service

if command -v loginctl >/dev/null 2>&1 && [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" != yes ]]; then
  echo "To start the node after reboot before logging in, run once: sudo loginctl enable-linger $USER"
fi
