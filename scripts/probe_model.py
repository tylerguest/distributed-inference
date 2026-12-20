#!/usr/bin/env python3
"""Run tinygrad's single-machine model benchmark for the Pool bring-up model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_MODEL = (
  "https://huggingface.co/lmstudio-community/SmolLM2-135M-Instruct-GGUF/resolve/"
  "b9a82130400d025dd4b52aa03e3542e4be36cc30/SmolLM2-135M-Instruct-Q8_0.gguf"
)

def positive_int(value: str) -> int:
  parsed = int(value)
  if parsed <= 0:
    raise argparse.ArgumentTypeError("must be greater than zero")
  return parsed

def main() -> int:
  project_root = Path(__file__).resolve().parents[1]
  lock_values = dict(line.split("=", 1) for line in (project_root / "tinygrad.lock").read_text().splitlines() if line and not line.startswith("#"))
  sibling_tinygrad = project_root.parent / "tinygrad"
  default_tinygrad = sibling_tinygrad if (sibling_tinygrad / "tinygrad" / "llm" / "cli.py").is_file() else None

  parser = argparse.ArgumentParser(description="Check a small one-machine baseline using tinygrad's LLM benchmark.")
  parser.add_argument(
    "--model",
    default=DEFAULT_MODEL,
    help="tinygrad model alias, URL, or local GGUF/Hugging Face model path (default: SmolLM2 135M Q8_0)",
  )
  parser.add_argument(
    "--prefill-tokens",
    type=positive_int,
    default=16,
    help="synthetic prompt token budget for the baseline (default: 16)",
  )
  parser.add_argument(
    "--decode-tokens",
    type=positive_int,
    default=8,
    help="tokens to decode after prefill (default: 8)",
  )
  parser.add_argument(
    "--serve",
    nargs="?",
    const=8000,
    type=positive_int,
    metavar="PORT",
    help="run the OpenAI-compatible server on localhost (default port: 8000)",
  )
  parser.add_argument(
    "--max-context",
    type=positive_int,
    default=1024,
    help="maximum context allocation (default: 1024)",
  )
  parser.add_argument(
    "--device",
    default="CPU",
    help="tinygrad device backend (default: CPU)",
  )
  parser.add_argument(
    "--tinygrad-path",
    type=Path,
    default=default_tinygrad,
    help="tinygrad source checkout; defaults to ../tinygrad when present",
  )
  args = parser.parse_args()

  env = os.environ.copy()
  # tinygrad reads DEV to choose its default backend.
  env["DEV"] = args.device
  if args.tinygrad_path is not None:
    tinygrad_path = args.tinygrad_path.expanduser().resolve()
    cli_file = tinygrad_path / "tinygrad" / "llm" / "cli.py"
    if not cli_file.is_file():
      parser.error(f"--tinygrad-path does not contain tinygrad/llm/cli.py: {tinygrad_path}")
    revision = subprocess.run(
      ["git", "-C", str(tinygrad_path), "rev-parse", "HEAD"],
      capture_output=True,
      text=True,
      check=False,
    )
    if revision.returncode == 0 and revision.stdout.strip() != lock_values["commit"]:
      parser.error(
        f"tinygrad checkout is at {revision.stdout.strip()[:12]}, but Pool pins "
        f"{lock_values['commit'][:12]} on {lock_values['branch']}; switch that checkout first"
      )
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(tinygrad_path) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

  command = [
    sys.executable,
    "-m",
    "tinygrad.llm.cli",
    "--model",
    args.model,
    "--max_context",
    str(args.max_context),
  ]
  print(f"tinygrad model probe: {args.model}", flush=True)
  print(f"device: {args.device}", flush=True)
  print("tinygrad will fetch the weights if they are not cached.", flush=True)
  if args.serve is not None:
    command.extend(["--host", "127.0.0.1", "--serve", str(args.serve)])
    print(f"serving locally at http://127.0.0.1:{args.serve}", flush=True)
  else:
    command.extend(["--benchmark", f"{args.prefill_tokens},{args.decode_tokens}"])
    print(f"prefill budget: {args.prefill_tokens}; decode tokens: {args.decode_tokens}", flush=True)
  print("command:", " ".join(command), flush=True)
  return subprocess.run(command, env=env, check=False).returncode

if __name__ == "__main__":
  raise SystemExit(main())
