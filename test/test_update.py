import hashlib
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

from pool.update import Release, available_release, install_release, latest_release, update_notice

class TestPoolUpdate(unittest.TestCase):
  @staticmethod
  def pinned_wheel():
    wheel = io.BytesIO()
    with ZipFile(wheel, "w") as archive:
      archive.writestr("distributed_inference_pool-0.2.0.data/data/share/pool/tinygrad.lock",
                       "repository=https://github.com/tylerguest/tinygrad\ncommit=" + "d" * 40 + "\n")
    return wheel.getvalue()

  @staticmethod
  def descriptor(version="0.2.0", digest="f" * 64, protocol_min=1, protocol_max=1):
    return json.dumps({"version": version, "sha256": digest, "worker_protocol_min": protocol_min,
                       "worker_protocol_max": protocol_max}).encode()

  def test_latest_release_reads_github_descriptor_and_builds_wheel_url(self):
    descriptor = self.descriptor()
    with patch("pool.update.urlopen", return_value=io.BytesIO(descriptor)):
      release = latest_release()
    self.assertEqual(release, Release("0.2.0",
                                      "https://github.com/tylerguest/distributed-inference/releases/download/v0.2.0/"
                                      "distributed_inference_pool-0.2.0-py3-none-any.whl", "f" * 64, 1, 1))

  def test_no_published_release_is_not_an_update_failure(self):
    with patch("pool.update.urlopen", side_effect=HTTPError("url", 404, "not found", {}, None)):
      self.assertIsNone(latest_release())

  def test_prerelease_is_not_offered_on_the_stable_channel(self):
    with patch("pool.update.urlopen", return_value=io.BytesIO(self.descriptor("0.2.0rc1"))):
      self.assertIsNone(latest_release())

  def test_invalid_release_digest_and_protocol_range_are_rejected(self):
    cases = (self.descriptor(digest="z" * 64), self.descriptor(protocol_min=2, protocol_max=1),
             self.descriptor(protocol_min=True, protocol_max=1))
    for descriptor in cases:
      with self.subTest(descriptor=descriptor), patch("pool.update.urlopen", return_value=io.BytesIO(descriptor)):
        with self.assertRaisesRegex(ValueError, "invalid"):
          latest_release()

  def test_update_is_offered_only_for_a_newer_release(self):
    release = Release("0.2.0", "https://github.com/tylerguest/distributed-inference/releases/download/v0.2.0/wheel.whl",
                      "f" * 64, 1, 1)
    self.assertIsNone(available_release("0.2.0", lambda: release))
    self.assertEqual(available_release("0.1.0", lambda: release), release)

  def test_notice_tells_the_owner_to_update_and_restart(self):
    release = Release("0.2.0", "https://github.com/tylerguest/distributed-inference/releases/download/v0.2.0/wheel.whl",
                      "f" * 64, 1, 1)
    message = update_notice("0.1.0", lambda: release)
    self.assertEqual(message, "Pool 0.2.0 is available. Stop this node, run `pool update`, then restart it.")

  def test_install_checks_wheel_hash_before_calling_pip(self):
    wheel = self.pinned_wheel()
    release = Release("0.2.0", "https://github.com/tylerguest/distributed-inference/releases/download/v0.2.0/"
                      "distributed_inference_pool-0.2.0-py3-none-any.whl", hashlib.sha256(wheel).hexdigest(), 1, 1)
    calls = []

    def run(command, check):
      calls.append((command, check, Path(command[-2]).read_bytes()))
      return subprocess.CompletedProcess(command, 0)

    with patch("pool.update.urlopen", return_value=io.BytesIO(wheel)):
      self.assertEqual(install_release(release, run), 0)
    self.assertEqual(calls[0][1:], (False, wheel))
    self.assertIn("pip", calls[0][0])
    self.assertIn("tinygrad @ git+https://github.com/tylerguest/tinygrad@" + "d" * 40, calls[0][0])

  def test_install_rejects_wheel_with_wrong_hash(self):
    release = Release("0.2.0", "https://github.com/tylerguest/distributed-inference/releases/download/v0.2.0/wheel.whl",
                      "0" * 64, 1, 1)
    with patch("pool.update.urlopen", return_value=io.BytesIO(b"changed")), patch("pool.update.subprocess.run") as run:
      with self.assertRaisesRegex(ValueError, "SHA-256"):
        install_release(release)
    run.assert_not_called()

if __name__ == "__main__":
  unittest.main()
