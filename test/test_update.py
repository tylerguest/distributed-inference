from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from pool.update import Update, available_update, install_update, installed_revision, latest_revision, start_notifier, \
  update_notice

class TestPoolUpdate(unittest.TestCase):
  revision = "a" * 40
  previous = "b" * 40

  def test_latest_revision_reads_the_public_main_ref(self):
    calls = []

    def run(command, **kwargs):
      calls.append((command, kwargs))
      return subprocess.CompletedProcess(command, 0, self.revision + "\trefs/heads/main\n", "")

    self.assertEqual(latest_revision(run), self.revision)
    self.assertEqual(calls[0][0], ["git", "ls-remote", "https://github.com/tylerguest/distributed-inference.git",
                                   "refs/heads/main"])
    self.assertEqual(calls[0][1]["timeout"], 3.0)

  def test_latest_revision_rejects_empty_or_malformed_remote_results(self):
    for output in ("", "wrong\trefs/heads/main\n", self.revision + "\trefs/heads/dev\n"):
      with self.subTest(output=output):
        def run(command, **kwargs):
          return subprocess.CompletedProcess(command, 0, output, "")

        with self.assertRaisesRegex(ValueError, "invalid main revision"):
          latest_revision(run)

  def test_latest_revision_reports_git_failure(self):
    def run(command, **kwargs):
      return subprocess.CompletedProcess(command, 128, "", "network error")

    with self.assertRaisesRegex(RuntimeError, "network error"):
      latest_revision(run)

  def test_installed_revision_requires_clean_main_checkout(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      (root / ".git").touch()
      results = iter(("main\n", "", self.revision))

      def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, next(results), "")

      self.assertEqual(installed_revision(root, run), self.revision)

  def test_installed_revision_skips_dirty_or_non_main_checkout(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      (root / ".git").touch()

      def branch_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "work\n", "")

      self.assertIsNone(installed_revision(root, branch_run))
      results = iter(("main\n", " M src/pool/node.py\n"))

      def dirty_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, next(results), "")

      self.assertIsNone(installed_revision(root, dirty_run))

  def test_update_is_available_only_when_main_differs(self):
    self.assertIsNone(available_update(self.revision, lambda: self.revision))
    self.assertEqual(available_update(self.previous, lambda: self.revision), Update(self.revision))

  def test_update_notice_tells_the_owner_to_update_locally(self):
    message = update_notice(self.previous, lambda: self.revision)
    self.assertEqual(message, f"Pool update {self.revision[:12]} is available. Stop this node, run `pool update`, "
                     "then restart it.")

  def test_unavailable_git_does_not_interrupt_node_startup(self):
    with patch("pool.update.installed_revision", side_effect=FileNotFoundError):
      start_notifier()

  def test_install_fast_forwards_local_main_and_sets_up_tinygrad(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      (root / ".git").touch()
      calls = []

      def run(command, **kwargs):
        calls.append(command)
        arguments = command[3:] if command[0] == "git" else command[1:]
        if arguments[:2] == ["branch", "--show-current"]:
          return subprocess.CompletedProcess(command, 0, "main\n", "")
        if arguments[:2] == ["status", "--porcelain"]:
          return subprocess.CompletedProcess(command, 0, "", "")
        if arguments[:2] == ["rev-parse", "HEAD"]:
          return subprocess.CompletedProcess(command, 0, self.previous, "")
        if arguments[:2] == ["rev-parse", "FETCH_HEAD"]:
          return subprocess.CompletedProcess(command, 0, self.revision, "")
        return subprocess.CompletedProcess(command, 0, "", "")

      self.assertEqual(install_update(Update(self.revision), root, run), 0)
      self.assertTrue(any(command[3:7] == ["fetch", "--quiet", "origin", "main"] for command in calls))
      self.assertTrue(any(command[3:6] == ["merge", "--ff-only", self.revision] for command in calls))
      self.assertTrue(any(command[-3:] == ["--upgrade", "--editable", str(root)] for command in calls))
      self.assertTrue(any(command[-3:] == ["-m", "pool.cli", "setup"] for command in calls))

  def test_install_fast_forwards_a_real_local_checkout(self):
    with tempfile.TemporaryDirectory() as temporary:
      base = Path(temporary)
      origin, seed, project = base / "origin.git", base / "seed", base / "project"
      subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
      subprocess.run(["git", "init", "--initial-branch=main", str(seed)], check=True, capture_output=True)
      subprocess.run(["git", "-C", str(seed), "config", "user.name", "Pool Test"], check=True)
      subprocess.run(["git", "-C", str(seed), "config", "user.email", "pool-test@example.invalid"], check=True)
      (seed / "state.txt").write_text("initial\n", encoding="utf-8")
      subprocess.run(["git", "-C", str(seed), "add", "state.txt"], check=True)
      subprocess.run(["git", "-C", str(seed), "commit", "-m", "initial"], check=True, capture_output=True)
      subprocess.run(["git", "-C", str(seed), "remote", "add", "origin", str(origin)], check=True)
      subprocess.run(["git", "-C", str(seed), "push", "--set-upstream", "origin", "main"], check=True,
                     capture_output=True)
      subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
      subprocess.run(["git", "clone", str(origin), str(project)], check=True, capture_output=True)
      (seed / "state.txt").write_text("updated\n", encoding="utf-8")
      subprocess.run(["git", "-C", str(seed), "commit", "-am", "update"], check=True, capture_output=True)
      subprocess.run(["git", "-C", str(seed), "push", "origin", "main"], check=True, capture_output=True)
      revision = subprocess.run(["git", "-C", str(seed), "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
      setup_commands = []

      def run(command, **kwargs):
        if command[0] == "git":
          return subprocess.run(command, **kwargs)
        setup_commands.append(command)
        return subprocess.CompletedProcess(command, 0)

      self.assertEqual(install_update(Update(revision), project, run), 0)
      installed = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], check=True, capture_output=True,
                                 text=True).stdout.strip()
      self.assertEqual(installed, revision)
      self.assertEqual((project / "state.txt").read_text(encoding="utf-8"), "updated\n")
      self.assertEqual(len(setup_commands), 2)

  def test_pool_install_failure_skips_tinygrad_setup(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      (root / ".git").touch()
      commands = []

      def run(command, **kwargs):
        commands.append(command)
        arguments = command[3:] if command[0] == "git" else command[1:]
        if arguments[:2] == ["branch", "--show-current"]:
          return subprocess.CompletedProcess(command, 0, "main\n", "")
        if arguments[:2] == ["rev-parse", "HEAD"]:
          return subprocess.CompletedProcess(command, 0, self.previous, "")
        if arguments[:2] == ["rev-parse", "FETCH_HEAD"]:
          return subprocess.CompletedProcess(command, 0, self.revision, "")
        if "pip" in command:
          return subprocess.CompletedProcess(command, 7, "", "install failed")
        return subprocess.CompletedProcess(command, 0, "", "")

      self.assertEqual(install_update(Update(self.revision), root, run), 7)
      self.assertFalse(any(command[-3:] == ["-m", "pool.cli", "setup"] for command in commands))

if __name__ == "__main__":
  unittest.main()
