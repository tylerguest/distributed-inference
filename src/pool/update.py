"""Check and install owner-approved Pool releases."""

import hashlib
from io import BytesIO
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from packaging.version import InvalidVersion, Version

PACKAGE_NAME = "distributed-inference-pool"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE_NAME}/json"
CHECK_TIMEOUT = 3.0
CHECK_INTERVAL = 6 * 60 * 60

def latest_release(url: str = PYPI_URL) -> tuple[str, str, str] | None:
  request = Request(url, headers={"User-Agent": "Pool-update-check/1"})
  with urlopen(request, timeout=CHECK_TIMEOUT) as response:
    metadata = json.load(response)
  if metadata.get("info", {}).get("name", "").lower().replace("_", "-") != PACKAGE_NAME:
    raise ValueError("package index returned metadata for a different project")
  releases = metadata.get("releases", {})
  candidates = []
  for version, files in releases.items():
    try:
      parsed = Version(version)
    except InvalidVersion:
      continue
    if not parsed.is_prerelease and not parsed.is_devrelease:
      candidates.append((parsed, version, files))
  if not candidates:
    return None
  _, version, files = max(candidates)
  wheel = next((item for item in files if item["filename"].endswith("-py3-none-any.whl")), None)
  if wheel is None:
    raise ValueError(f"release {version} has no universal Python wheel")
  return version, wheel["url"], wheel["digests"]["sha256"]

def available_release(current_version: str, fetch_latest=latest_release) -> tuple[str, str, str] | None:
  latest = fetch_latest()
  if latest is None or Version(latest[0]) <= Version(current_version):
    return None
  return latest

def install_release(release: tuple[str, str, str], run=subprocess.run) -> int:
  _, artifact_url, expected_hash = release
  request = Request(artifact_url, headers={"User-Agent": "Pool-owner-update/1"})
  with urlopen(request, timeout=30.0) as response:
    artifact = response.read()
  actual_hash = hashlib.sha256(artifact).hexdigest()
  if actual_hash != expected_hash:
    raise ValueError("downloaded Pool wheel failed its PyPI SHA-256 check")
  try:
    with ZipFile(BytesIO(artifact)) as wheel:
      lock_name = next(name for name in wheel.namelist() if name.endswith(".data/data/share/pool/tinygrad.lock"))
      values = dict(line.split("=", 1) for line in wheel.read(lock_name).decode().splitlines()
                    if line and not line.startswith("#"))
  except (BadZipFile, StopIteration, UnicodeDecodeError, ValueError) as error:
    raise ValueError("Pool release does not contain a valid pinned tinygrad runtime") from error
  repository, commit = values.get("repository", ""), values.get("commit", "")
  if not repository.startswith("https://") or len(commit) != 40 or not all(char in "0123456789abcdef" for char in commit):
    raise ValueError("Pool release does not contain a valid pinned tinygrad runtime")
  runtime = f"tinygrad @ git+{repository}@{commit}"
  with TemporaryDirectory(prefix="pool-update-") as temporary:
    wheel_name = urlparse(artifact_url).path.rsplit("/", 1)[-1]
    wheel_path = f"{temporary}/{wheel_name}"
    with open(wheel_path, "wb") as wheel:
      wheel.write(artifact)
    result = run([sys.executable, "-m", "pip", "install", "--upgrade", wheel_path, runtime], check=False)
  return result.returncode

def start_notifier(current_version: str) -> None:
  def notify() -> None:
    while True:
      try:
        release = available_release(current_version)
        if release is not None:
          print(f"Pool {release[0]} is available. Stop this node, run `pool update`, then restart it.", file=sys.stderr,
                flush=True)
          return
      except (OSError, ValueError, KeyError, TypeError):
        pass
      sleep(CHECK_INTERVAL)

  Thread(target=notify, name="pool-update-check", daemon=True).start()
