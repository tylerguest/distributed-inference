import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pool.cli import _read_config, _running_node, _save_runtime_settings, _start, _update, _write_config
from pool.update import Update

class TestNodeConfiguration(unittest.TestCase):
  def test_configuration_is_saved_with_restricted_permissions_and_reloaded(self):
    with tempfile.TemporaryDirectory() as temporary:
      path = Path(temporary) / "pool" / "node.json"
      _write_config({"range_index": 1, "host": "0.0.0.0", "device": "CUDA:PTX"}, path)
      self.assertEqual(_read_config(path), {"range_index": 1, "host": "0.0.0.0", "device": "CUDA:PTX"})
      self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
      self.assertEqual(json.loads(path.read_text())["config_version"], 1)

  def test_invalid_configuration_is_rejected(self):
    with tempfile.TemporaryDirectory() as temporary:
      path = Path(temporary) / "node.json"
      path.write_text('{"config_version": 2, "node": {}}')
      with self.assertRaisesRegex(ValueError, "configuration is invalid"):
        _read_config(path)

  def test_dashboard_hardware_settings_are_saved_for_restart(self):
    with tempfile.TemporaryDirectory() as temporary:
      path = Path(temporary) / "node.json"
      _write_config({"range_index": 1, "device": "CPU"}, path)
      _save_runtime_settings(path, "CUDA:0", 1024 * 1024 ** 2)
      self.assertEqual(_read_config(path), {"range_index": 1, "device": "CUDA:0", "gpu_contribution_bytes": 1024 * 1024 ** 2})
      _save_runtime_settings(path, "CPU", None)
      self.assertEqual(_read_config(path), {"range_index": 1, "device": "CPU"})

  def test_stale_node_pid_is_removed(self):
    with tempfile.TemporaryDirectory() as temporary:
      path = Path(temporary) / "node.pid"
      path.write_text("74512")
      with patch("pool.cli.os.kill", side_effect=ProcessLookupError):
        self.assertIsNone(_running_node(path))
      self.assertFalse(path.exists())

  def test_start_saves_settings_then_runs_the_node_command(self):
    with tempfile.TemporaryDirectory() as temporary:
      config_path = Path(temporary) / "node.json"
      pid_path = Path(temporary) / "node.pid"
      args = argparse.Namespace(range_index=1, gguf=Path("model.gguf"), manifest=None, host="0.0.0.0", port=None,
                                node_id="node-b", device=None, gpu=True, gpu_contribution_mib=1024,
                                tls_ca=None, tls_cert=None, tls_key=None, allow_insecure_lan=True,
                                seed_from="192.168.1.5:8766,192.168.1.6:8766")
      with patch("pool.cli._config_path", return_value=config_path), patch("pool.cli._pid_path", return_value=pid_path), \
          patch("pool.cli._running_node", return_value=None), patch("pool.cli.start_notifier"), \
          patch("pool.node.main", return_value=0) as node_main:
        self.assertEqual(_start(args, argparse.ArgumentParser()), 0)
      self.assertEqual(_read_config(config_path), {"range_index": 1, "gguf": "model.gguf", "host": "0.0.0.0", "node_id": "node-b",
                                                  "device": "CUDA:PTX", "gpu_contribution_bytes": 1024 * 1024 ** 2,
                                                  "allow_insecure_lan": True, "seed_from": "192.168.1.5:8766,192.168.1.6:8766",
                                                  "port": 8765})
      node_main.assert_called_once_with(["serve", "--range-index", "1", "--gguf", "model.gguf", "--host", "0.0.0.0",
                                         "--port", "8765", "--node-id", "node-b", "--device", "CUDA:PTX",
                                         "--gpu-contribution-bytes", str(1024 * 1024 ** 2), "--allow-insecure-lan",
                                         "--seed-from", "192.168.1.5:8766,192.168.1.6:8766",
                                         "--settings-path", str(config_path)])

  def test_update_cannot_change_the_runtime_while_node_is_running(self):
    update = Update("a" * 40)
    with patch("pool.cli.installed_revision", return_value="b" * 40), patch("pool.cli.available_update", return_value=update), \
        patch("pool.cli._node_service_active", return_value=False), patch("pool.cli._running_node", return_value=1234), \
        patch("pool.cli.install_update") as install:
      with self.assertRaises(SystemExit):
        _update(argparse.Namespace(check=False), argparse.ArgumentParser())
    install.assert_not_called()

  def test_owner_update_restarts_only_the_local_node_service(self):
    update = Update("a" * 40)
    with patch("pool.cli.installed_revision", return_value="b" * 40), patch("pool.cli.available_update", return_value=update), \
        patch("pool.cli._node_service_active", return_value=True), patch("pool.cli._node_service") as service, \
        patch("pool.cli.install_update", return_value=0) as install:
      self.assertEqual(_update(argparse.Namespace(check=False), argparse.ArgumentParser()), 0)
    install.assert_called_once_with(update)
    self.assertEqual([call.args[0] for call in service.call_args_list], ["stop", "start"])

  def test_update_check_does_not_install_anything(self):
    update = Update("a" * 40)
    with patch("pool.cli.installed_revision", return_value="b" * 40), patch("pool.cli.available_update", return_value=update), \
        patch("pool.cli.install_update") as install:
      self.assertEqual(_update(argparse.Namespace(check=True), argparse.ArgumentParser()), 0)
    install.assert_not_called()

  def test_update_check_reports_current_main_revision(self):
    output = StringIO()
    with patch("pool.cli.installed_revision", return_value="a" * 40), patch("pool.cli.available_update", return_value=None), \
        redirect_stdout(output):
      self.assertEqual(_update(argparse.Namespace(check=True), argparse.ArgumentParser()), 0)
    self.assertEqual(output.getvalue().strip(), "Pool is up to date.")

if __name__ == "__main__":
  unittest.main()
