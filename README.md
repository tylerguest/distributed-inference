# Pool

Pool is a peer-to-peer inference project inspired by Petals. Volunteer workers host contiguous model-layer ranges; a local gateway routes inference across a selected pool.

## Current implementation slice

The development and first distributed-proof model is **SmolLM2 135M Instruct Q8_0**, a small GGUF checkpoint suitable for CPU bring-up. The file is about 145 MB. The probe defaults to the CPU backend, delegates to tinygrad's own benchmark, and uses a sibling `../tinygrad` checkout automatically when present. The expected tinygrad branch and exact commit are recorded in [`tinygrad.lock`](tinygrad.lock); the probe rejects a different source-checkout commit. This first proves local load, prefill, and decode; distributed proof will add layer splitting, worker processes, and a multi-machine route. Qwen3 0.6B is deferred until this path works and hardware is available.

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

## First distributed model manifest

The [SmolLM2 manifest](manifests/smollm2-135m-instruct-q8_0.json) records the pinned GGUF and splits its 30 blocks into two CPU ranges, `[0, 15)` and
`[15, 30)`. The first range uses the token embeddings. The final range uses those same weights for the output projection, plus the final normalization.
Both budgets include the shared tensor. The weight and KV figures are estimates; the loopback demo reports process memory after loading and after inference.

```bash
python3 scripts/check_model_manifest.py /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

The checker verifies the versions, range coverage, and artifact. Its reported SHA-256 identifies the exact manifest file bytes.

## Stage protocol demo

From the repository root, run:

```bash
python3 -u -m pool.demo_stage_protocol
```

The demo uses the two SmolLM2 ranges with synthetic tensors. It prints each applied step, a retry after a simulated lost reply, rejected requests, and
reservation cleanup. The [protocol types and fake worker](pool/stage_protocol.py) run in one process without loading weights.

A session binds the protocol version, manifest digest, range, worker instance, request ID, session ID, and route epoch. Step 0 prefills the prompt.
Each following step decodes one token per sequence at the worker's last applied position. The most recent step retains its input and reply so the same
request can be retried idempotently. If its result is gone, the caller must rebuild the session with a fresh ID. Closing, cancelling, or expiring the
session releases its KV reservation. The fake worker uses its own monotonic clock for deadlines. A future transport must translate relative time budgets
into that worker's clock.

## CPU range comparison

```bash
python3 -u -m pool.compare_ranges /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

If the GGUF is in the default tinygrad download cache, the path can be omitted. The command verifies the file and tinygrad pin, runs the two ranges with
independent KV caches, and compares all last-position logits and the greedy token against the stock full-model loader. Both paths receive the same token
history. Use `--prompt 'The capital of France is'` to compare a text input. The stage boundary retains float32 hidden states in this local comparison.
The printed weight sizes count packed GGUF tensors selected by each loader. These counts do not include runtime buffers or KV cache.

## In-process inference

```bash
python3 -u -m pool.demo_coordinator --prompt 'The capital of France is' --max-new-tokens 5
```

The coordinator sends prefill and decode steps to two local tinygrad workers through the stage protocol. Each stage prints its position, output shape, and
elapsed time. The final stage returns logits for greedy sampling at the coordinator. Each request gets fresh KV state while the ranges share their loaded
weights across sessions. Close a partially consumed `generate()` iterator to cancel and release both reservations.

## Loopback worker demo

Run `python3 -u -m pool.demo_loopback` to compare the in-process route with two spawned CPU workers over localhost TCP. The demo reports token IDs,
per-stage times, per-process RSS/high-water/PSS, and sampled aggregate PSS for the gateway and workers. It prints the manifest's Q8 weight size,
FP16-equivalent estimate, and KV budget. PSS apportions shared pages across processes; runtime and temporary allocations remain included. Add
`--verify-failures` to force a socket timeout and retry, cancel a timed-out call, exercise the one-connection backlog under concurrent health traffic,
stop a worker during a request, and rerun on a replacement worker.

Use `--shards N` to split the 30 transformer blocks into N contiguous worker ranges, up to one worker per block. For example,
`python3 -u -m pool.demo_loopback --shards 30 --max-new-tokens 2 --prompt 'Hello'` starts 30 separate worker processes on this host and compares their
greedy tokens with the two-range Stage 4 route. This checks process, protocol, and route fan-out; the workers still share one machine and loopback network.
Use `--gpu-workers N` to place the first N ranges on tinygrad's `CUDA:PTX` backend while the remaining ranges stay on CPU. For example,
`python3 -u -m pool.demo_loopback --shards 2 --gpu-workers 1 --max-new-tokens 2 --prompt 'Hello'` checks a one-GPU, one-CPU route against Stage 4.
GPU status includes the detected card model and VRAM capacity; CPU status includes the host processor and logical thread count.

## OpenAI-compatible Pool gateway

Start the local two-worker API with:

```bash
python3 -u -m pool.gateway --host 127.0.0.1 --port 8001
```

Open the user dashboard at `http://127.0.0.1:8001/`. It shows the configured worker ranges, each worker's detected hardware, live process status and memory,
recent stage timings, a VRAM contribution slider, and a chat panel that streams through the same API. `GET /api/status` supplies the local runtime details.
The dashboard labels this accurately as a single-host proof; there is no catalog or public peer discovery behind it yet. Pass `--shards 30` to launch one
worker process per SmolLM2 block instead of the default two. Add `--gpu-workers 1` to run the first range on CUDA while the other 29 use CPU.
The summary shows summed worker PSS and the applied Pool VRAM budget; its secondary label reports observed GPU use or estimated route use.
Live budget headroom still accounts for GPU memory used by the desktop and other applications.
To place the complete model on one GPU worker and use no CPU worker stages, start with `--shards 1 --gpu-workers 1 --gpu-device CUDA:PTX`.
The dashboard budget control moves a contiguous prefix of blocks to one GPU worker and leaves the rest on CPU. A zero budget selects CPU-only;
`--gpu-budget-mib N` sets the initial budget. The estimate includes half-precision weights, the configured KV cache, and runtime headroom, and keeps
512 MiB of currently free VRAM reserved for the OS and other applications. If the running route already exceeds current free headroom, its present
setting stays selectable so it can be kept or reduced. This is a conservative placement estimate, not a CUDA-enforced allocation quota.
The [harness examples](examples/harnesses/README.md) include a verified Pi chat-only setup and an OpenCode configuration scaffold pending tool-call support.

It serves `GET /v1/models`, non-streaming `POST /v1/chat/completions`, and streamed SSE chat completions. The model's GGUF chat template and tokenizer
format messages before they enter the worker route. This first slice accepts text messages, greedy `temperature: 0`, and one active completion; unsupported
sampling and tool parameters return structured errors. It caps request bodies at 1 MiB and returns HTTP 429 while the single route is busy. Jinja2 must be
installed in the active virtual environment.

Clients may send an `Idempotency-Key` of 1–128 visible ASCII characters. Reusing the key with the same JSON request replays the completed JSON or SSE
response for up to ten minutes after its most recent use, subject to 128 entries and 8 MiB of cached response data. Reusing it with a different body
returns HTTP 409. If a request is still running, disconnected, failed, or its response exceeded the cache budget, a retry returns HTTP 409 instead of
starting another generation. This cache is local, in-memory, and not a stream resume mechanism; a gateway restart forgets it.

## Regression tests

Run the deterministic unit and local HTTP tests from the repository root with:

```bash
.venv/bin/python -m unittest discover -s test -v
.venv/bin/ruff check .
```

The tests use tinygrad at the commit recorded in `tinygrad.lock`. They exercise fake workers, CPU tensors, and loopback sockets without downloading a model or
requiring a GPU. Real-weight logits comparisons and accelerator checks remain explicit manual proofs because they depend on the pinned model artifact and
available hardware.

## Code style

Python follows tinygrad's 2-space indentation, 150-character line limit, and compact blank-line style: one blank line between top-level blocks and no trailing blank line. Run `ruff check .` before committing; keep this spacing when editing because Ruff's formatter expands top-level separation.

Start with the [central architecture overview and complete roadmap](roadmap/architecture-and-roadmap.md). Supporting paper and repository reviews, architecture pages, and planning artifacts are in `roadmap/`; that directory is intentionally ignored by this implementation repository.
