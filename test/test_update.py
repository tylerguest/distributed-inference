import hashlib
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pool.update import available_release, install_release, latest_release

class TestPoolUpdate(unittest.TestCase):
  @staticmethod
  def pinned_wheel():
    wheel = io.BytesIO()
    with ZipFile(wheel, "w") as archive:
      archive.writestr("distributed_inference_pool-0.2.0.data/data/share/pool/tinygrad.lock",
                       "repository=https://github.com/tylerguest/tinygrad\ncommit=" + "d" * 40 + "\n")
    return wheel.getvalue()

  def metadata(self):
    wheel = b"test wheel"
    return wheel, json.dumps({"info": {"name": "distributed-inference-pool"}, "releases": {
      "0.1.0": [{"filename": "distributed_inference_pool-0.1.0-py3-none-any.whl", "url": "https://files.test/pool.whl",
                 "digests": {"sha256": hashlib.sha256(wheel).hexdigest()}}],
      "0.2.0rc1": [{"filename": "distributed_inference_pool-0.2.0rc1-py3-none-any.whl", "url": "https://files.test/rc.whl",
                    "digests": {"sha256": "0" * 64}}]}}).encode()

  def test_latest_release_ignores_prereleases_and_selects_universal_wheel(self):
    wheel, metadata = self.metadata()
    with patch("pool.update.urlopen", return_value=io.BytesIO(metadata)):
      self.assertEqual(latest_release(), ("0.1.0", "https://files.test/pool.whl", hashlib.sha256(wheel).hexdigest()))

  def test_update_is_offered_only_for_a_newer_release(self):
    release = ("0.2.0", "https://files.test/pool.whl", "f" * 64)
    self.assertIsNone(available_release("0.2.0", lambda: release))
    self.assertEqual(available_release("0.1.0", lambda: release), release)

  def test_install_checks_wheel_hash_before_calling_pip(self):
    wheel = self.pinned_wheel()
    release = ("0.2.0", "https://files.test/distributed_inference_pool-0.2.0-py3-none-any.whl", hashlib.sha256(wheel).hexdigest())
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
    with patch("pool.update.urlopen", return_value=io.BytesIO(b"changed")), patch("pool.update.subprocess.run") as run:
      with self.assertRaisesRegex(ValueError, "SHA-256"):
        install_release(("0.2.0", "https://files.test/pool.whl", "0" * 64))
    run.assert_not_called()

if __name__ == "__main__":
  unittest.main()
