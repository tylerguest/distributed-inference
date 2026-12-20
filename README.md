# Pool

Pool is a peer-to-peer inference project inspired by Petals. Volunteer workers host contiguous model-layer ranges; a local gateway routes inference across a selected pool.

## Current implementation slice

The first code slice is a single-machine feasibility probe using **SmolLM2 135M Instruct Q8_0**, a small GGUF checkpoint suitable for CPU bring-up. The file is about 145 MB. The probe defaults to the CPU backend, delegates to tinygrad's own benchmark, and uses a sibling `../tinygrad` checkout automatically when present. The expected tinygrad branch and exact commit are recorded in [`tinygrad.lock`](tinygrad.lock); the probe rejects a different source-checkout commit. This only exercises local load, prefill, and decode; Qwen3 0.6B remains the planned multi-machine proof model.

```bash
python3 scripts/probe_model.py
```

The default model URL downloads weights on first use. It points to the [pinned SmolLM2 GGUF file](https://huggingface.co/lmstudio-community/SmolLM2-135M-Instruct-GGUF/commit/b9a82130400d025dd4b52aa03e3542e4be36cc30); its SHA-256 is `40f7094960b6ede829145d102ca79451b364b27d9d8694d4406e002024cff357`. To use another local checkpoint:

```bash
python3 scripts/probe_model.py --model /path/to/model.gguf
```

The backend can be changed with `--device CUDA` or another tinygrad device name when available.

To use tinygrad's PTX renderer on CUDA:

```bash
python3 scripts/probe_model.py --device CUDA:PTX
```

To start tinygrad's OpenAI-compatible chat server on localhost:

```bash
.venv/bin/python scripts/probe_model.py --device CUDA:PTX --serve
```

It serves `/v1/models` and `/v1/chat/completions` on `http://127.0.0.1:8000`. Press Ctrl+C to stop it.

## Code style

Python follows tinygrad's 2-space indentation, 150-character line limit, and compact blank-line style: one blank line between top-level blocks and no trailing blank line. Run `ruff check .` before committing; keep this spacing when editing because Ruff's formatter expands top-level separation.

Detailed design notes, architecture pages, and the staged roadmap are in the local `roadmap/` directory. That directory is intentionally ignored by this implementation repository.
