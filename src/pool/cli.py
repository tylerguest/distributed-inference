"""Owner-facing Pool node and update commands."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from pool import __version__
from pool.update import available_release, install_release, start_notifier

NODE_FIELDS = ("range_index", "gguf", "manifest", "host", "port", "node_id", "device", "gpu_contribution_bytes", "tls_ca",
               "tls_cert", "tls_key", "allow_insecure_lan")

def _config_path() -> Path:
  base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
  return base / "pool" / "node.json"

def _pid_path() -> Path:
  base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
  return base / "pool" / "node.pid"

def _read_config(path: Path | None = None) -> dict:
  config_path = path or _config_path()
  try:
    config = json.loads(config_path.read_text(encoding="utf-8"))
  except FileNotFoundError:
    return {}
  if not isinstance(config, dict) or config.get("config_version") != 1 or not isinstance(config.get("node"), dict):
    raise ValueError(f"node configuration is invalid: {config_path}")
  return config["node"]

def _write_config(settings: dict, path: Path | None = None) -> None:
  config_path = path or _config_path()
  config_path.parent.mkdir(parents=True, exist_ok=True)
  temporary = config_path.with_suffix(".tmp")
  temporary.write_text(json.dumps({"config_version": 1, "node": settings}, indent=2) + "\n", encoding="utf-8")
  os.chmod(temporary, 0o600)
  temporary.replace(config_path)

def _save_runtime_settings(path: Path, device: str, budget_bytes: int | None) -> None:
  settings = _read_config(path)
  settings["device"] = device
  if budget_bytes is None:
    settings.pop("gpu_contribution_bytes", None)
  else:
    settings["gpu_contribution_bytes"] = budget_bytes
  _write_config(settings, path)

def _running_node(path: Path | None = None) -> int | None:
  pid_path = path or _pid_path()
  try:
    pid = int(pid_path.read_text(encoding="ascii").strip())
  except FileNotFoundError:
    return None
  except (ValueError, OSError):
    pid_path.unlink(missing_ok=True)
    return None
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    pid_path.unlink(missing_ok=True)
    return None
  except PermissionError:
    return pid
  return pid

def _set_running(path: Path | None = None) -> Path:
  pid_path = path or _pid_path()
  pid_path.parent.mkdir(parents=True, exist_ok=True)
  pid_path.write_text(str(os.getpid()), encoding="ascii")
  return pid_path

def _clear_running(path: Path) -> None:
  try:
    if path.read_text(encoding="ascii").strip() == str(os.getpid()):
      path.unlink()
  except OSError:
    pass

def _start(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
  try:
    settings = _read_config()
  except (OSError, ValueError) as error:
    parser.error(str(error))
  supplied = {field: getattr(args, field) for field in NODE_FIELDS if getattr(args, field) is not None}
  if args.gpu:
    if args.device is not None:
      parser.error("choose either --gpu or --device")
    supplied["device"] = "CUDA:PTX"
  if args.gpu_contribution_mib is not None:
    supplied["gpu_contribution_bytes"] = args.gpu_contribution_mib * 1024 ** 2
  if args.device is not None and not args.device.upper().startswith("CUDA"):
    settings.pop("gpu_contribution_bytes", None)
  supplied = {key: str(value) if isinstance(value, Path) else value for key, value in supplied.items()}
  settings.update(supplied)
  if "range_index" not in settings:
    parser.error("set --range-index the first time you start a node")
  running_pid = _running_node()
  if running_pid is not None:
    parser.error(f"Pool node {running_pid} is already running")
  settings.setdefault("host", "127.0.0.1")
  settings.setdefault("port", 8765)
  settings.setdefault("device", "CPU")
  settings.setdefault("node_id", f"node-{settings['range_index']}")
  try:
    _write_config(settings)
  except OSError as error:
    parser.error(f"could not save node settings: {error}")
  node_args = ["serve"]
  for field in NODE_FIELDS:
    value = settings.get(field)
    option = "--" + field.replace("_", "-")
    if value is None or value is False:
      continue
    if value is True:
      node_args.append(option)
    else:
      node_args.extend((option, str(value)))
  node_args.extend(("--settings-path", str(_config_path())))
  pid_path = _set_running()
  start_notifier(__version__)
  try:
    from pool.node import main as node_main
    return node_main(node_args)
  finally:
    _clear_running(pid_path)

def _update(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
  if not args.check:
    running_pid = _running_node()
    if running_pid is not None:
      parser.error(f"stop Pool node {running_pid} before running `pool update`")
  try:
    release = available_release(__version__)
  except (OSError, ValueError, KeyError, TypeError) as error:
    print(f"Could not check for a Pool update: {error}", file=sys.stderr)
    return 1
  if release is None:
    print("No newer stable Pool release is available." if args.check else "No newer Pool release is published yet.")
    return 0
  version = release.version
  if args.check:
    print(f"Pool {version} is available. Stop the node, then run `pool update` to install it.")
    return 0
  print(f"Installing Pool {version} from GitHub Releases...", flush=True)
  try:
    result = install_release(release)
  except (OSError, ValueError) as error:
    print(f"Pool update failed: {error}", file=sys.stderr)
    return 1
  if result:
    print(f"Pool update failed with pip exit status {result}.", file=sys.stderr)
    return result
  print(f"Pool {version} installed. Start your node again with `pool node start`.")
  return 0

def _setup() -> int:
  from pool.model import DEFAULT_MANIFEST, add_tinygrad_path, tinygrad_requirement

  try:
    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    add_tinygrad_path(manifest["tinygrad_commit"])
  except (OSError, RuntimeError, ValueError, KeyError):
    requirement = tinygrad_requirement()
    print("Installing Pool's pinned tinygrad runtime...", flush=True)
    result = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", requirement], check=False)
    if result.returncode:
      print(f"Runtime setup failed with pip exit status {result.returncode}.", file=sys.stderr)
      return result.returncode
    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    add_tinygrad_path(manifest["tinygrad_commit"])
  print("Pinned tinygrad runtime is ready.")
  return 0

def main() -> int:
  parser = argparse.ArgumentParser(prog="pool", description=__doc__)
  parser.add_argument("--version", action="version", version=f"Pool {__version__}")
  commands = parser.add_subparsers(dest="command", required=True)
  node = commands.add_parser("node", help="manage this computer's inference node")
  node_commands = node.add_subparsers(dest="node_command", required=True)
  start = node_commands.add_parser("start", help="start or restart this node with saved settings")
  start.add_argument("--range-index", type=int, help="model range hosted by this node; required on first start")
  start.add_argument("--gguf", type=Path, help="verified model artifact")
  start.add_argument("--manifest", type=Path, help="model manifest")
  start.add_argument("--host", help="listen address; use 0.0.0.0 for LAN access")
  start.add_argument("--port", type=int, help="listening port")
  start.add_argument("--node-id", help="stable node identity")
  device = start.add_mutually_exclusive_group()
  device.add_argument("--gpu", action="store_true", help="use tinygrad CUDA:PTX")
  device.add_argument("--device", help="tinygrad device, such as CPU or CUDA:PTX")
  start.add_argument("--gpu-contribution-mib", type=int, help="maximum VRAM contribution budget")
  start.add_argument("--tls-ca", type=Path, help="CA certificate for peer authentication")
  start.add_argument("--tls-cert", type=Path, help="node certificate")
  start.add_argument("--tls-key", type=Path, help="node private key")
  network = start.add_mutually_exclusive_group()
  network.add_argument("--allow-insecure-lan", action="store_const", const=True, default=None,
                       help="allow unencrypted trusted LAN links")
  network.add_argument("--require-tls", dest="allow_insecure_lan", action="store_const", const=False,
                       help="disable unencrypted LAN links")
  update = commands.add_parser("update", help="check for or install a Pool release")
  update.add_argument("--check", action="store_true", help="only check whether a release is available")
  commands.add_parser("setup", help="install or verify the tinygrad revision pinned by this Pool release")
  args = parser.parse_args()
  if args.command == "node" and args.node_command == "start":
    return _start(args, start)
  if args.command == "update":
    return _update(args, update)
  if args.command == "setup":
    return _setup()
  return 2

if __name__ == "__main__":
  raise SystemExit(main())
