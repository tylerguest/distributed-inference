#!/usr/bin/env bash
set -euo pipefail

if (($# < 2)); then
  echo "Usage: $0 <install|update|restart|status|logs> <ssh-target> [node options]" >&2
  echo "Set POOL_NODE_B_REPO if the remote checkout is not ~/repos/distributed-inference." >&2
  exit 2
fi

action="$1"
target="$2"
shift 2
remote_repo='"$HOME/repos/distributed-inference"'
if [[ -n "${POOL_NODE_B_REPO:-}" ]]; then
  printf -v remote_repo '%q' "$POOL_NODE_B_REPO"
fi

remote_command="set -euo pipefail; cd $remote_repo;"
case "$action" in
  install)
    remote_command+=" git pull --ff-only origin main; ./scripts/install_node_service.sh"
    for argument in "$@"; do
      printf -v quoted '%q' "$argument"
      remote_command+=" $quoted"
    done
    ;;
  update)
    if (($#)); then
      echo "update does not take node options; configure them with install" >&2
      exit 2
    fi
    remote_command+=" git pull --ff-only origin main; systemctl --user restart pool-node.service;"
    remote_command+=" systemctl --user is-active --quiet pool-node.service; echo 'Node B updated and running.'"
    ;;
  restart)
    if (($#)); then
      echo "restart does not take node options" >&2
      exit 2
    fi
    remote_command+=" systemctl --user restart pool-node.service; systemctl --user is-active --quiet pool-node.service;"
    remote_command+=" echo 'Node B restarted and running.'"
    ;;
  status)
    if (($#)); then
      echo "status does not take node options" >&2
      exit 2
    fi
    remote_command+=" systemctl --user --no-pager --full status pool-node.service"
    ;;
  logs)
    if (($#)); then
      echo "logs does not take node options" >&2
      exit 2
    fi
    remote_command+=" journalctl --user -u pool-node.service -n 60 --no-pager"
    ;;
  *)
    echo "Unknown operation: $action" >&2
    exit 2
    ;;
esac

printf -v quoted_command '%q' "$remote_command"
exec ssh "$target" "bash -lc $quoted_command"
