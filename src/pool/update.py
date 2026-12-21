"""Check for owner-approved updates from the public Pool Git repository."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import sleep

REPOSITORY = "https://github.com/tylerguest/distributed-inference.git"
BRANCH = "main"
CHECK_TIMEOUT = 3.0
CHECK_INTERVAL = 6 * 60 * 60

@dataclass(frozen=True)
class Update:
  revision: str

def _project_root() -> Path:
  return Path(__file__).resolve().parents[2]

def _valid_revision(revision: object) -> bool:
  return isinstance(revision, str) and len(revision) == 40 and all(char in "0123456789abcdef" for char in revision)

def _git(root: Path, *arguments: str, run=subprocess.run, timeout: float = CHECK_TIMEOUT) -> subprocess.CompletedProcess:
  return run(["git", "-C", str(root), *arguments], capture_output=True, text=True, check=False, timeout=timeout)

def latest_revision(run=subprocess.run) -> str:
  result = run(["git", "ls-remote", REPOSITORY, f"refs/heads/{BRANCH}"], capture_output=True, text=True, check=False,
               timeout=CHECK_TIMEOUT)
  if result.returncode:
    raise RuntimeError(result.stderr.strip() or "could not check the Pool repository")
  values = result.stdout.split()
  if len(values) != 2 or values[1] != f"refs/heads/{BRANCH}" or not _valid_revision(values[0]):
    raise ValueError("Pool repository returned an invalid main revision")
  return values[0]

def installed_revision(root: Path | None = None, run=subprocess.run) -> str | None:
  project = root or _project_root()
  if not (project / ".git").exists():
    return None
  branch = _git(project, "branch", "--show-current", run=run)
  if branch.returncode or branch.stdout.strip() != BRANCH:
    return None
  status = _git(project, "status", "--porcelain", run=run)
  if status.returncode or status.stdout.strip():
    return None
  revision = _git(project, "rev-parse", "HEAD", run=run)
  value = revision.stdout.strip()
  return value if revision.returncode == 0 and _valid_revision(value) else None

def available_update(current_revision: str, fetch_latest=latest_revision) -> Update | None:
  revision = fetch_latest()
  if not _valid_revision(revision):
    raise ValueError("Pool repository returned an invalid revision")
  return None if revision == current_revision else Update(revision)

def install_update(update: Update, root: Path | None = None, run=subprocess.run) -> int:
  project = root or _project_root()
  if installed_revision(project, run) is None:
    raise ValueError("Pool update needs a clean checkout of the main branch")
  fetched = _git(project, "fetch", "--quiet", "origin", BRANCH, run=run, timeout=60.0)
  if fetched.returncode:
    raise RuntimeError(fetched.stderr.strip() or "could not fetch Pool main")
  fetched_revision = _git(project, "rev-parse", "FETCH_HEAD", run=run)
  if fetched_revision.returncode or fetched_revision.stdout.strip() != update.revision:
    raise RuntimeError("Pool main changed during the update check; run `pool update` again")
  merged = _git(project, "merge", "--ff-only", update.revision, run=run, timeout=60.0)
  if merged.returncode:
    raise RuntimeError(merged.stderr.strip() or "could not fast-forward Pool main")
  installed = run([sys.executable, "-m", "pip", "install", "--upgrade", "--editable", str(project)], check=False)
  if installed.returncode:
    return installed.returncode
  setup = run([sys.executable, "-m", "pool.cli", "setup"], check=False)
  return setup.returncode

def update_notice(current_revision: str, fetch_latest=latest_revision) -> str | None:
  update = available_update(current_revision, fetch_latest)
  if update is None:
    return None
  return f"Pool update {update.revision[:12]} is available. Stop this node, run `pool update`, then restart it."

def start_notifier() -> None:
  try:
    current_revision = installed_revision()
  except (OSError, subprocess.SubprocessError):
    return
  if current_revision is None:
    return

  def notify() -> None:
    while True:
      try:
        message = update_notice(current_revision)
        if message is not None:
          print(message, file=sys.stderr, flush=True)
          return
      except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError):
        pass
      sleep(CHECK_INTERVAL)

  Thread(target=notify, name="pool-update-check", daemon=True).start()
