"""Check and install owner-approved Pool releases from GitHub Releases."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from packaging.version import InvalidVersion, Version

PACKAGE_NAME = "distributed_inference_pool"
RELEASE_URL = "https://github.com/tylerguest/distributed-inference/releases/latest/download/pool-release.json"
RELEASE_DOWNLOAD_URL = "https://github.com/tylerguest/distributed-inference/releases/download"
CHECK_TIMEOUT = 3.0
CHECK_INTERVAL = 6 * 60 * 60

@dataclass(frozen=True)
class Release:
  version: str
  artifact_url: str
  sha256: str
  worker_protocol_min: int
  worker_protocol_max: int

def latest_release(url: str = RELEASE_URL) -> Release | None:
  request = Request(url, headers={"User-Agent": "Pool-update-check/1"})
  try:
    with urlopen(request, timeout=CHECK_TIMEOUT) as response:
      metadata = json.load(response)
  except HTTPError as error:
    if error.code == 404:
      return None
    raise
  if not isinstance(metadata, dict):
    raise ValueError("Pool release metadata must be a JSON object")
  try:
    version = Version(metadata["version"])
  except (InvalidVersion, KeyError, TypeError) as error:
    raise ValueError("Pool release metadata has an invalid version") from error
  if version.is_prerelease or version.is_devrelease:
    return None
  version_text = str(version)
  digest = metadata.get("sha256")
  protocol_min = metadata.get("worker_protocol_min")
  protocol_max = metadata.get("worker_protocol_max")
  if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
    raise ValueError("Pool release metadata has an invalid SHA-256 digest")
  if (type(protocol_min) is not int or type(protocol_max) is not int or protocol_min < 1 or
      protocol_max < protocol_min):
    raise ValueError("Pool release metadata has an invalid worker protocol range")
  wheel_name = f"{PACKAGE_NAME}-{version_text}-py3-none-any.whl"
  artifact_url = f"{RELEASE_DOWNLOAD_URL}/v{version_text}/{wheel_name}"
  return Release(version_text, artifact_url, digest, protocol_min, protocol_max)

def available_release(current_version: str, fetch_latest=latest_release) -> Release | None:
  latest = fetch_latest()
  if latest is None or Version(latest.version) <= Version(current_version):
    return None
  return latest

def install_release(release: Release, run=subprocess.run) -> int:
  request = Request(release.artifact_url, headers={"User-Agent": "Pool-owner-update/1"})
  with urlopen(request, timeout=30.0) as response:
    artifact = response.read()
  actual_hash = hashlib.sha256(artifact).hexdigest()
  if actual_hash != release.sha256:
    raise ValueError("downloaded Pool wheel failed its GitHub release SHA-256 check")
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
    wheel_name = release.artifact_url.rsplit("/", 1)[-1]
    wheel_path = f"{temporary}/{wheel_name}"
    with open(wheel_path, "wb") as wheel:
      wheel.write(artifact)
    result = run([sys.executable, "-m", "pip", "install", "--upgrade", wheel_path, runtime], check=False)
  return result.returncode

def update_notice(current_version: str, fetch_latest=latest_release) -> str | None:
  release = available_release(current_version, fetch_latest)
  if release is None:
    return None
  return f"Pool {release.version} is available. Stop this node, run `pool update`, then restart it."

def start_notifier(current_version: str) -> None:
  def notify() -> None:
    while True:
      try:
        message = update_notice(current_version)
        if message is not None:
          print(message, file=sys.stderr, flush=True)
          return
      except (OSError, ValueError, KeyError, TypeError):
        pass
      sleep(CHECK_INTERVAL)

  Thread(target=notify, name="pool-update-check", daemon=True).start()
