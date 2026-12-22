# Pool

Pool is a peer-to-peer inference project inspired by Petals. Volunteer workers host contiguous model-layer ranges; a local gateway routes inference across a selected pool.

## Project layout

- `src/pool/` contains the protocol, coordinator, worker transport, model loading, and local gateway.
- `scripts/` contains developer commands and local stage demos.
- `web/` contains the optional standalone dashboard served by the gateway.
- `test/` contains deterministic regression tests; `manifests/` pins the model contract.
- `examples/` contains client configuration examples; `roadmap/` contains the canonical architecture and staged implementation plan.

Run module commands from the repository root with `PYTHONPATH=src`; this keeps the source package out of the top-level project directory.

## Current implementation slice

The development and first distributed-proof model is **SmolLM2 135M Instruct Q8_0**, a small GGUF checkpoint suitable for CPU bring-up. The file is about 145 MB. The probe defaults to the CPU backend, delegates to tinygrad's own benchmark, and uses a sibling `../tinygrad` checkout automatically when present. The expected tinygrad branch and exact commit are recorded in [`tinygrad.lock`](tinygrad.lock); the probe rejects a different source-checkout commit. Pool now has local stage splitting, worker processes, a local API, and a manually configured direct P2P route that has been exercised across two PCs on a LAN. Qwen3 0.6B is deferred until this path is repeatable and hardware is available.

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
PYTHONPATH=src python3 -m pool.model verify /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

The checker verifies the versions, range coverage, and artifact. Its reported SHA-256 identifies the exact manifest file bytes.

## Stage protocol demo

From the repository root, run:

```bash
PYTHONPATH=src python3 -u -m scripts.demo_stage_protocol
```

The demo uses the two SmolLM2 ranges with synthetic tensors. It prints each applied step, a retry after a simulated lost reply, rejected requests, and
reservation cleanup. The [protocol types and fake worker](src/pool/protocol.py) run in one process without loading weights.

A session binds the protocol version, manifest digest, range, worker instance, request ID, session ID, and route epoch. Step 0 prefills the prompt.
Each following step decodes one token per sequence at the worker's last applied position. The most recent step retains its input and reply so the same
request can be retried idempotently. If its result is gone, the caller must rebuild the session with a fresh ID. Closing, cancelling, or expiring the
session releases its KV reservation. The fake worker uses its own monotonic clock for deadlines. A future transport must translate relative time budgets
into that worker's clock.

## CPU range comparison

```bash
PYTHONPATH=src python3 -u -m pool.model compare /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

If the GGUF is in the default tinygrad download cache, the path can be omitted. The command verifies the file and tinygrad pin, runs the two ranges with
independent KV caches, and compares all last-position logits and the greedy token against the stock full-model loader. Both paths receive the same token
history. Use `--prompt 'The capital of France is'` to compare a text input. The stage boundary retains float32 hidden states in this local comparison.
The printed weight sizes count packed GGUF tensors selected by each loader. These counts do not include runtime buffers or KV cache.

## In-process inference

```bash
PYTHONPATH=src python3 -u -m scripts.demo_coordinator --prompt 'The capital of France is' --max-new-tokens 5
```

The coordinator sends prefill and decode steps to two local tinygrad workers through the stage protocol. Each stage prints its position, output shape, and
elapsed time. The final stage returns logits for greedy sampling at the coordinator. Each request gets fresh KV state while the ranges share their loaded
weights across sessions. Close a partially consumed `generate()` iterator to cancel and release both reservations.

## Loopback worker demo

Run `PYTHONPATH=src python3 -u -m scripts.demo_loopback` to compare the in-process route with two spawned CPU workers over localhost TCP. The demo reports token IDs,
per-stage times, per-process RSS/high-water/PSS, and sampled aggregate PSS for the gateway and workers. It prints the manifest's Q8 weight size,
FP16-equivalent estimate, and KV budget. PSS apportions shared pages across processes; runtime and temporary allocations remain included. Add
`--verify-failures` to force a socket timeout and retry, cancel a timed-out call, exercise the one-connection backlog under concurrent health traffic,
stop a worker during a request, and rerun on a replacement worker.

Use `--shards N` to split the 30 transformer blocks into N contiguous worker ranges, up to one worker per block. For example,
`PYTHONPATH=src python3 -u -m scripts.demo_loopback --shards 30 --max-new-tokens 2 --prompt 'Hello'` starts 30 separate worker processes on this host and compares their
greedy tokens with the two-range Stage 4 route. This checks process, protocol, and route fan-out; the workers still share one machine and loopback network.
Use `--gpu-workers N` to place the first N ranges on tinygrad's `CUDA:PTX` backend while the remaining ranges stay on CPU. For example,
`PYTHONPATH=src python3 -u -m scripts.demo_loopback --shards 2 --gpu-workers 1 --max-new-tokens 2 --prompt 'Hello'` checks a one-GPU, one-CPU route against Stage 4.
GPU status includes the detected card model and VRAM capacity; CPU status includes the host processor and logical thread count.

## User-run Pool nodes and a two-PC route

Each participating computer runs a native node process. A node verifies the pinned GGUF and manifest, loads one assigned contiguous model range, keeps that
range's KV cache, and serves stage RPCs. The first node receives token IDs from the gateway and forwards hidden activations directly to the next node. Final
logits return to the gateway through the peer route. The gateway coordinates sessions and samples tokens; it does not relay hidden activations between stages.

### Start a node on another computer

Clone Pool on the other computer, then run this one command from its folder:

```bash
git clone https://github.com/tylerguest/distributed-inference.git && cd distributed-inference && ./scripts/start_node.sh 1
```

The script creates `.venv`, fetches and checks out Pool's pinned tinygrad revision, downloads SmolLM2 on first run, and starts range 1 as `node-b`. The public
repository does not require a GitHub login. It prints the LAN IP and opens the node on the LAN. Each node stores the full GGUF file and loads only its assigned
range. On a computer with a working NVIDIA driver, add `--gpu` to run that range on `CUDA:PTX`:

```bash
./scripts/start_node.sh 1 --gpu
```

To provide the missing model from another Pool peer on the LAN, start a seed service on a computer that already has the verified model:

```bash
./.venv/bin/pool seed serve --host 0.0.0.0 --allow-insecure-lan
```

Then start the new node with that peer's address. The launcher skips its Hugging Face download and the node fetches, checks, and atomically installs the
pieces before loading its range:

```bash
./scripts/start_node.sh 1 --gpu --seed-from 192.168.4.10:8766
```

`--seed-from` accepts a comma-separated list of seed addresses. The downloader uses up to four concurrent piece streams, rotates requests among listed
peers, and retries another peer if a source is unavailable or serves a bad piece. All peers must have the same manifest. Run
`pool seed fetch --seed 192.168.4.10:8766,192.168.4.11:8766 --allow-insecure-lan` to fetch and verify the model without starting a worker. This is a model
setup path; it does not make inference tokens faster. Insecure mode is for a trusted LAN only.

The shortcut checks for `nvidia-smi` first. For another tinygrad backend, pass its name with `--device`, such as `--device CUDA:PTX`.
The dashboard now lets you select CPU or an available NVIDIA GPU for each supported node and set that node's contribution limit. A hardware change
reloads the node's assigned range after inference is idle. Older running nodes need the updated node code before these controls appear. You can also set
an initial GPU contribution at startup:

```bash
./scripts/start_node.sh 1 --gpu --gpu-contribution-mib 1024
```

The dashboard sums node contribution limits and reports actual worker VRAM use separately. A contribution is an upper budget for the assigned range, not
reserved memory: the loaded range may use less than the selected amount.

On the gateway computer, start range 0 in one terminal. This example uses its NVIDIA GPU; omit `--gpu` to run on CPU:

```bash
./scripts/start_node.sh 0 --gpu
```

Then start the gateway in another terminal, using the LAN IP printed by Node B:

```bash
./scripts/start_lan_gateway.sh 192.168.4.37
```

The gateway writes the two-node route, then prints local and LAN dashboard URLs on port 8002. Open the LAN URL from either computer on the Wi-Fi network.
This development command serves the dashboard and inference API on the LAN without encryption, so use it only on a trusted network. Tailscale and
certificate setup are not needed. The current proof has manually supplied seed addresses; catalog discovery, NAT traversal, and route repair are later stages.

### Benchmark a live two-node route

Use the route benchmark to separate first-token latency, steady decode throughput, session/coordinator overhead, prefill/decode worker service time,
and payload volume.
It uses the active `.node-certs/lan-route.json`, formats the prompt with the same GGUF chat template as the gateway, and ignores EOS so each sample
generates the requested number of tokens:

```bash
.venv/bin/python scripts/benchmark_route.py --allow-insecure-lan --tokens 8 --warmup 1 --repeats 5 \
  --reference-device CUDA:PTX --json-output /tmp/pool-route-benchmark.json
```

The first sample exposes startup or JIT effects; warmups are excluded from the steady-state summary. The lightweight session-health probe is a control-plane
round trip, not an inference latency measurement. Stage timing and activation-byte totals appear after both nodes run code that reports those optional timing fields;
older node processes remain compatible but report those details as unavailable until their owner updates and restarts them. The estimated inter-node residual
still includes protocol and server overhead, so it is not a pure network ping. Compare fixed prompts, token counts, warmup counts, and hardware allocations
when comparing changes. The command never changes or restarts the owner-run nodes.
`--reference-device CUDA:PTX` adds a single all-block tinygrad worker on one local GPU. It uses the same range loader and JIT path, but no LAN RPC, so it
shows the cost and speed of running this model on one device. Model loading is reported separately from generation samples. Omit this option or use `CPU`
if the gateway computer has no suitable accelerator.

### Owner-controlled updates

The node checks the public Pool `main` branch in the background and prints a notice when a newer commit is available. The check does not affect inference,
and the node never installs or restarts itself. The owner applies the update on that same computer; Pool does not need access to the machine from elsewhere.

For a node started in a terminal, stop it with Ctrl+C when convenient, then run:

```bash
.venv/bin/pool update
.venv/bin/pool node start
```

The saved node range, hardware choice, VRAM budget, identity, and model cache remain in place. `pool update --check` checks availability without changing
anything. If the node was installed as the optional user service with `scripts/install_node_service.sh`, running `.venv/bin/pool update` stops and starts
that local service around the update. Update commands run on the same computer as the node; the dashboard and peers cannot control node software.

The updater requires a clean `main` checkout, fetches the public repository, fast-forwards to the exact commit it checked, reinstalls this checkout in the
local virtual environment, then verifies or installs the tinygrad commit pinned by the new manifest. The initial setup remains one `git clone` and one
`scripts/start_node.sh` command. Existing checkouts can join this flow by running `git pull --ff-only origin main` once on the node computer, then restarting
through `scripts/start_node.sh`; later updates are initiated from that node computer with `pool update`.

## OpenAI-compatible Pool gateway

Start the local two-worker API with:

```bash
PYTHONPATH=src python3 -u -m pool.gateway --host 127.0.0.1 --port 8001
```

Open the user dashboard at `http://127.0.0.1:8001/`. It shows the configured worker ranges, each worker's detected hardware, live process status and memory,
recent stage or end-to-end route timing, GPU contribution controls, and a chat panel that streams through the same API. `GET /api/status` supplies runtime details.
The dashboard labels the local worker route accurately; there is no central catalog or public peer discovery behind it yet. Pass `--shards 30` to launch one
worker process per SmolLM2 block instead of the default two. Add `--gpu-workers 1` to run the first range on CUDA while the other 29 use CPU.
The summary shows summed worker PSS and the applied Pool VRAM budget; its secondary label reports observed GPU use or estimated route use.
Live budget headroom still accounts for GPU memory used by the desktop and other applications.
To place the complete model on one GPU worker and use no CPU worker stages, start with `--shards 1 --gpu-workers 1 --gpu-device CUDA:PTX`.
The dashboard budget control moves a contiguous prefix of blocks to one GPU worker and leaves the rest on CPU. A zero budget selects CPU-only;
`--gpu-budget-mib N` sets the initial budget. The estimate includes half-precision weights, the configured KV cache, and runtime headroom, and keeps
512 MiB of currently free VRAM reserved for the OS and other applications. If the running route already exceeds current free headroom, its present
setting stays selectable so it can be kept or reduced. This is a conservative placement estimate, not a CUDA-enforced allocation quota.
The [harness examples](examples/harnesses/README.md) include a verified Pi chat-only setup and an OpenCode configuration example. The gateway accepts
OpenAI function definitions and tool-result messages, and translates declared calls wrapped as `<tool_call>{...}</tool_call>` into JSON and SSE
`tool_calls` responses. It returns tool requests to the harness; the gateway never runs user tools. This API support does not make SmolLM2 tool-capable,
so actual calls still depend on a model and chat template that emit the supported envelope.

It serves `GET /v1/models`, non-streaming `POST /v1/chat/completions`, and streamed SSE chat completions. The model's GGUF chat template and tokenizer
format messages before they enter the worker route. This first slice accepts text and tool-result messages, function definitions, greedy `temperature: 0`,
and one active completion; unsupported sampling parameters return structured errors. It caps request bodies at 1 MiB and returns HTTP 429 while the single
route is busy. Jinja2 must be installed in the active virtual environment.

Clients may send an `Idempotency-Key` of 1–128 visible ASCII characters. Reusing the key with the same JSON request replays the completed JSON or SSE
response for up to ten minutes after its most recent use, subject to 128 entries and 8 MiB of cached response data. Reusing it with a different body
returns HTTP 409. If a request is still running, disconnected, failed, or its response exceeded the cache budget, a retry returns HTTP 409 instead of
starting another generation. This cache is local, in-memory, and not a stream resume mechanism; a gateway restart forgets it.

## Regression tests

Run the deterministic unit and local HTTP tests from the repository root with:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s test -v
.venv/bin/ruff check .
```

The tests use tinygrad at the commit recorded in `tinygrad.lock`. They exercise fake workers, CPU tensors, and loopback sockets without downloading a model or
requiring a GPU. Real-weight logits comparisons and accelerator checks remain explicit manual proofs because they depend on the pinned model artifact and
available hardware.

## Code style

Python follows tinygrad's 2-space indentation, 150-character line limit, and compact blank-line style: one blank line between top-level blocks and no trailing blank line. Run `ruff check .` before committing; keep this spacing when editing because Ruff's formatter expands top-level separation.

Start with the [central architecture overview and complete roadmap](roadmap/architecture-and-roadmap.md). Supporting paper and repository reviews, architecture pages, and planning artifacts are in `roadmap/`; that directory is intentionally ignored by this implementation repository.
