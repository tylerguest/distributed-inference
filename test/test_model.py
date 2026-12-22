import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pool.model import add_tinygrad_path, artifact_piece_hashes, check_manifest, ensure_model, tinygrad_requirement

class TestModelDownload(unittest.TestCase):
  def test_manifest_verifies_piece_hashes_and_full_file_hash(self):
    data = b"a" * 1024 + b"tail"
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      model_path, manifest_path = root / "model.gguf", root / "manifest.json"
      model_path.write_bytes(data)
      pieces = [data[:1024], data[1024:]]
      manifest = {
        "manifest_version": 1,
        "worker_protocol_version": 1,
        "model_id": "piece-test",
        "artifact": {"sha256": hashlib.sha256(data).hexdigest(), "file_bytes": len(data), "piece_size_bytes": 1024,
                     "piece_sha256": [hashlib.sha256(piece).hexdigest() for piece in pieces]},
        "architecture": {"block_count": 1, "kv_heads": 1, "head_dim": 1},
        "proof": {"max_context": 4, "batch_size": 1,
                  "ranges": [{"start_block": 0, "end_block_exclusive": 1, "fp16_kv_bytes": 16}]},
      }
      manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
      self.assertEqual(artifact_piece_hashes(model_path, 1024), manifest["artifact"]["piece_sha256"])
      self.assertEqual(check_manifest(manifest_path, model_path), hashlib.sha256(manifest_path.read_bytes()).hexdigest())
      manifest["artifact"]["piece_sha256"][0] = "0" * 64
      manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
      with self.assertRaisesRegex(ValueError, "piece SHA-256"):
        check_manifest(manifest_path, model_path)

  def test_download_checks_pinned_size_and_hash_before_saving(self):
    data = b"small test model"
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest_path, model_path = root / "manifest.json", root / "cache" / "model.gguf"
      manifest_path.write_text(json.dumps({"model_id": "test-model", "artifact": {
        "url": "https://models.test/model.gguf", "file_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}))
      with patch("pool.model.urlopen", return_value=io.BytesIO(data)):
        ensure_model(manifest_path, model_path)
      self.assertEqual(model_path.read_bytes(), data)
      self.assertFalse(model_path.with_suffix(".gguf.part").exists())

  def test_bad_download_is_removed(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest_path, model_path = root / "manifest.json", root / "cache" / "model.gguf"
      manifest_path.write_text(json.dumps({"model_id": "test-model", "artifact": {
        "url": "https://models.test/model.gguf", "file_bytes": 5, "sha256": "0" * 64}}))
      with patch("pool.model.urlopen", return_value=io.BytesIO(b"wrong")):
        with self.assertRaisesRegex(ValueError, "pinned size or SHA-256"):
          ensure_model(manifest_path, model_path)
      self.assertFalse(model_path.exists())
      self.assertFalse(model_path.with_suffix(".gguf.part").exists())

  def test_installed_tinygrad_must_match_the_pinned_lock(self):
    commit = "a" * 40

    class Runtime:
      def __init__(self, runtime_commit):
        self.runtime_commit = runtime_commit

      def read_text(self, _name):
        return json.dumps({"url": "https://github.com/tylerguest/tinygrad",
                           "vcs_info": {"commit_id": self.runtime_commit}})

    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      lock = root / "tinygrad.lock"
      lock.write_text(f"repository=https://github.com/tylerguest/tinygrad\ncommit={commit}\n")
      with patch("pool.model.TINYGRAD_LOCK", lock), patch("pool.model.ROOT", root), \
          patch("pool.model.distribution", return_value=Runtime(commit)) as distribution:
        self.assertEqual(tinygrad_requirement(), f"tinygrad @ git+https://github.com/tylerguest/tinygrad@{commit}")
        add_tinygrad_path(commit)
        distribution.return_value = Runtime("b" * 40)
        with self.assertRaisesRegex(RuntimeError, "pinned commit"):
          add_tinygrad_path(commit)

if __name__ == "__main__":
  unittest.main()
