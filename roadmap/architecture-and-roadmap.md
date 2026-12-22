# Pool architecture and implementation roadmap

**Document role:** canonical overview of the current architecture, decisions, implementation status, and complete staged plan.
**Project goal:** make large language model inference possible through independent pools of volunteer machines that host model ranges.
**First proof target:** stream a SmolLM2 135M Instruct Q8_0 completion across two machines on a LAN, using two fixed ranges and preloaded weights.
**Updated:** 2026-12-21

This document is the central project plan. The files in [`notes/`](notes/) keep deeper source reviews and implementation detail; this page is the place to
start and the canonical roadmap. Pool takes the layer-pipeline idea from Petals, selected service lifecycle ideas from AI Horde, and tinygrad as the initial
model execution backend. It does not depend on any one P2P library as its architecture.

## 1. Project goal and current status

Pool aims to let a person pick a model and an independent pool, then send inference through volunteer workers that each host a contiguous range of model
blocks. A local gateway exposes a familiar OpenAI-compatible interface, so ordinary apps and coding-agent harnesses such as Pi and OpenCode can use it.

The initial proof is about correctness and a repeatable end-to-end path, not a high throughput target. Every decode token still crosses each assigned range in
sequence. Adding workers can make a model fit and can add capacity across separate requests, but replicas do not make one request's pipeline shorter.

### What exists today

- The pinned SmolLM2 135M Instruct Q8_0 GGUF loads and has been benchmarked with tinygrad on CPU and CUDA:PTX.
- The tinygrad whole-model OpenAI-compatible server has served a local chat request. This is a local baseline, not the Pool distributed runtime.
- The tinygrad dependency is pinned to `tylerguest/tinygrad` branch `pool-smollm-tokenizer` at commit `df612c65cf4d501e8aecb664144c0277926bb266` in
  [`tinygrad.lock`](../tinygrad.lock).
- The model file is pinned to Hugging Face revision `b9a82130400d025dd4b52aa03e3542e4be36cc30` and SHA-256
  `40f7094960b6ede829145d102ca79451b364b27d9d8694d4406e002024cff357`.
- The [SmolLM2 manifest](../manifests/smollm2-135m-instruct-q8_0.json) defines two CPU ranges, `[0, 15)` and `[15, 30)`. The output projection shares the
  token embedding tensor. Both worker budgets include it.
- The [stage protocol](../src/pool/protocol.py) has an in-process fake worker. The [demo](../scripts/demo_stage_protocol.py) exercises the two SmolLM2 ranges
  with synthetic tensors.
- The [tinygrad range runner](../src/pool/runtime.py) loads and executes both SmolLM2 CPU ranges. The [comparison](../src/pool/model.py) checks their
  last-position logits and greedy tokens against a separately loaded full model.
- The [coordinator](../src/pool/runtime.py) runs both CPU workers through the stage protocol and streams greedy token IDs in one process.
- The [node agent](../src/pool/node.py) verifies the manifest and artifact, serves one assigned range, reports hardware, and forwards hidden activations directly
  to the next peer. Mutual TLS is supported; the one-command LAN setup has an explicit unencrypted development mode for a trusted Wi-Fi network.
- The static two-node route has completed a physical LAN run. Each user starts their own node with `scripts/start_node.sh`; the gateway has no remote access
  to node software or the other computer's shell.
- The route benchmark records first-token latency, steady decode rate, per-stage service time, activation bytes, memory, and a same-device tinygrad reference.
  Its current two-GPU baseline is slower than the one-GPU reference on SmolLM2, so this distributed path currently proves cross-machine inference and capacity,
  not a speedup for a model that already fits on one card.
- The `pool` console command, `pool setup`, owner-run `pool update`, and one-command node launcher exist. Updates use a clean local checkout of public `main`;
  there is no prebuilt wheel or staged rollback release yet.
- Stage 9 now has manifest-pinned piece hashes, a bounded direct seed service, and a multi-peer downloader with atomic cache publication. The clean second-PC
  startup and ready-range acceptance gate is still pending; public seed discovery is a later catalog responsibility.
- The current two-node route still has no automatic failed-range replacement.
- Qwen3 0.6B, GLM, Kimi, browser/WebGPU workers, and 50 tokens/second are later goals, not first-proof requirements.

## 2. Architecture at a glance

Pool has a control plane for metadata, a data plane for inference, and a separate flow for model files. The catalog helps peers find each other; it never
proxies prompts or hidden activations.

![Pool architecture overview](architecture-overview.svg)

The chat client sends raw text to the local gateway. Workers receive token IDs or hidden states according to their position in the selected pool. The gateway
samples and streams the answer. In the target recovery path, intermediate workers also send activation copies to the gateway. Model seeders serve artifact
pieces, which workers verify locally against the pinned manifest.

### Main components

| Component | Responsibility | Does not own |
| --- | --- | --- |
| Dashboard | Browse the catalog, pass the selected model and pool to the local gateway, and show coverage, health, privacy, and correctness limits. | Model execution. |
| Central catalog/bootstrap | Publish model and pool metadata, signed peer offers, expiring leases, and bootstrap addresses; apply directory abuse controls. | Prompt text, activation payloads, generation output, or inference proxying. |
| Local Pool gateway | OpenAI-compatible API, model/template selection, tokenization, route selection, sampling, streaming, cancellation, operation IDs, and recovery history. | Coding-harness tools or worker-local KV. |
| Tinygrad stage worker | Load assigned weights, run a contiguous block range, maintain that range's session KV, and report backend/capacity/health. | Conversation sampling or the client's tool loop. |
| Weight seeder | Serve verified, content-addressed model pieces to other peers. | Prompts, activations, or inference sessions. |
| P2P transport/discovery | Authenticate peers, establish connections, and transfer stage inputs and outputs directly. | Model semantics or stage/session contract. |

One node can seed model weights, serve one or more inference ranges, act as a client, or combine those roles. Seeding model files and serving inference are
independent roles and advertisements.

## 3. Model sharding and inference flow

### How the model is split

The first cross-machine strategy is **pipeline or layer sharding**. Each worker executes a contiguous Transformer block range. In the initial layout, the
first range performs token embedding and any input normalization. The last range performs final normalization and the output projection. The manifest derives
layer counts and tensor shapes from the pinned GGUF and records shared tensors explicitly. If the checkpoint ties the embeddings and output weights, both
endpoint workers need access to that tensor. Count its resident copy in each worker's memory budget.

This is different from tensor parallelism. `Tensor.shard()` and tinygrad's `--shard` are useful for splitting tensor operations across devices, but they do not
by themselves let separate machines execute different Transformer block ranges. Tinygrad needs a Pool adapter that loads and runs only a selected range,
preserving attention masks, positions, prefill/decode behavior, and per-layer KV state. Tensor parallelism can later run inside one trusted host or tightly
connected group; frequent collectives across arbitrary WAN peers are out of the first design.

Each decode step traverses the entire route before the gateway can sample the next token. Single-chat latency includes compute, transfer, and queue time
along the route. One route should use the fewest stages that fit the model and balance their measured execution time; equal layer counts are not an objective.
Replicas and batching can raise aggregate throughput across requests, but do not shorten one request's sequential path. Track time to first token, steady-state
inter-token latency, and aggregate request/token throughput separately. A single chat at 50 tokens per second has a 20 ms budget for the complete decode step.

At scale, separate two scheduling loops. A slower **placement loop** assigns contiguous ranges and replicas to compatible workers, favoring measured network
locality and adequate range coverage. A fast **request-routing loop** chooses one complete path from those offers using current stage service time, link cost,
queue depth, KV capacity, and health. Keep active sessions pinned to their route so stage-local KV remains valid. Excess workers contribute alternative range
providers, complete route capacity, or failure backups; a single request should not involve every peer in the pool.

Treat the route candidates as a layer-indexed DAG: nodes are compatible providers for a contiguous range, and edges are measured links between providers whose
ranges are consecutive. Route search must cover the manifest exactly once and in order. Use observed pairwise RTT/transfer and stage compute rather than just
advertised GPU count. Keep placement changes slow and explicit; choose among ready routes at request admission without asking the catalog on every token.

Use request-level replication as the main way to grow aggregate serving capacity. Use tensor parallelism only inside a fast local group when measurements show
that its collectives pay off. For MoE models, evaluate expert parallelism inside such a group only after confirming the exact checkpoint architecture and runtime
support; do not make global WAN expert all-to-all the default.

For the proof, return the last position's logits to the gateway. A logit vector scales with vocabulary size, while a hidden state scales with hidden width.
Measure both payloads and the return hop before choosing where to run the output head or sampling for larger models.

### Request lifecycle

1. A client sends a chat request to the local Pool gateway. Pi/OpenCode or another harness remains responsible for local tools and permissions; it calls Pool
   through the OpenAI-compatible API.
2. The gateway applies the exact chat template and tokenizes locally. It validates the context and output budget, selects a compatible route within the
   requested pool, checks that each required link is reachable, and opens capacity reservations on every stage before sending token IDs.
3. For prefill, token IDs go to the first worker. That worker runs embedding and its assigned blocks, then forwards the hidden activation directly to the next
   worker. Each stage updates only its own KV state.
4. The final stage runs the remaining blocks, final normalization, and output projection, then returns logits to the gateway sampler.
5. The gateway selects a token and streams it to the client. For the next decode step, it sends that token ID to the first stage; the activation again passes
   through the same ordered route while each worker reuses its local KV.
6. The gateway tracks completed steps, emitted tokens, and sampler state. The first recovery implementation rebuilds worker KV from the original prompt and
   already generated token IDs. Later, with bounded activation history, a compatible replacement can replay just the failed range's inputs. If the gateway
   cannot reconcile the step or recover a compatible route, it returns an explicit error.

The local loopback process prototype relays activations through the gateway to simplify debugging. Native nodes forward activations directly stage to stage.
Gateway-side activation history for targeted recovery is a later stage. The catalog is never in either path.

### Model manifest and stage contract

Before making a network choice, Pool needs a small versioned contract. A manifest should identify the exact model artifact and revision, tokenizer/template,
context limit, architecture metadata, quantization, tensor ownership, file hash, estimated load memory, protocol version, and a stable digest. Start with a
fixed range map for SmolLM2. Record the piece hashes and redistribution terms before enabling peer weight downloads.

Each stage message should carry protocol version, manifest digest, route epoch, request/session IDs, range ID, sequence/step/position, tensor shape and dtype,
deadline, and cancellation state. Stage operations need load, health, open session, prefill, decode, input replay, and close/cancel. Workers advertise backend,
memory, range, context/KV capacity, supported features, observed speed, health, and expiring leases. These are compatibility and performance claims, not proof
of correct computation.

## 4. Pools, discovery, privacy, and trust

### Multiple pools for one model

One model can be hosted by several independent pools. A user selects a single pool for a request. A pool is a group of peers with a manifest, range coverage,
policies, and availability state. The catalog publishes peer addresses and offers. The gateway assembles the route and checks live capacity and reachability.

Public and private pools are both in the product plan. Private workers enforce pool membership on gateway-to-worker and worker-to-worker inference calls.
Use a private pool for sensitive prompts only when its operators and members are trusted. Workers can inspect inference data they receive, including token
IDs and hidden states. Link encryption protects that data in transit.

### Correctness and abuse

V1 public-pool correctness is best effort. Matching the artifact hash listed in a trusted manifest verifies the local artifact bytes. A signed offer identifies
who made the offer. Both checks leave remote execution unverified. Availability, protocol health, and sampled comparisons can provide separate fault signals.

The catalog can rate-limit pool creation and peer advertisements, manage signed identities and reports, and block abusive metadata. It cannot moderate prompt
content without seeing prompts. If a gateway or pool applies prompt moderation, the policy and prompt-visible component must be explicit. Public/private status
and correctness caveats should appear before a user submits a request.

### Networking and project references

- **Petals** is the main reference for remotely hosted Transformer ranges, pipeline routing, stage-local KV state, and replay-based recovery. Petals uses
  Hivemind components but does not provide P2P model-weight seeding.
- **AI Horde** is a reference for capability and limit declarations, bounded progress leases, idempotent API retries, worker availability, and clear feasibility
  reporting. It dispatches whole generation jobs to workers; it is not a layer-sharded activation pipeline.
- **Parallax** is the primary reference for future heterogeneous-pool scheduling: slow range/replica placement followed by per-request route selection across
  replicated range offers. Pool borrows those scheduling concepts, not its runtime or transport implementation; see [the Parallax review](notes/parallax-paper-review.md).
- **Hivemind** is a candidate for discovery/RPC experiments, behind a replaceable Pool interface. Its current remote-expert path is PyTorch-oriented, so it is
  not the tinygrad execution layer.
- **Syft** may offer privacy/policy concepts worth revisiting, but it is not required for the first architecture proof. It does not replace model-stage
  execution or the P2P routing contract.
- **tinygrad** is the initial inference backend. Its model loader, tokenizer, device backends, and whole-model server are useful building blocks and references.
  Pool owns the range runner, worker protocol, gateway, and P2P data plane around that backend.

### Software releases and owner-controlled updates

Node software updates are initiated by the node owner. A running node may check release metadata and print a CLI notice, but it never installs an update,
restarts itself, or accepts update commands from the gateway or catalog. The owner runs `pool update`, then starts the node again with `pool node start`.
Saved node configuration keeps the selected range, device, contribution budget, and update channel, so a restart does not require repeating setup flags.

The update check is an outbound metadata request to Pool's GitHub Releases feed. It is separate from the P2P inference data plane and from the catalog's
role in peer discovery. The notice contains the current and available versions and the exact update command. It appears at startup and periodically during
long-running sessions; a failed check never blocks inference. `pool update` checks again, verifies the selected release, updates the local installation,
and exits. It does not touch model weights, node identity, or user configuration.

The CLI should be a regular Python distribution with a stable `pool` console entry point. Build a wheel from the same versioned source, pin the exact
tinygrad revision in the release, and publish artifacts through a public release channel before inviting public contributors. The current repository is
private, so its Git checkout cannot be the product update source. GitHub Releases are the initial source for Pool artifacts; publishing a Pool package to
PyPI or requiring a node owner's PyPI login is out of scope. Python installers may still use a configured package index for missing dependencies. The
release descriptor includes the wheel digest and worker protocol range. Keep the previous installed version available until a staged update and rollback
path is implemented.

Each release descriptor records the version, pinned tinygrad revision through the wheel, artifact digest, and supported worker protocol range. Releases are
built and published from CI. The updater verifies the artifact hash and uses GitHub's HTTPS release distribution; do not build a custom cryptographic
update protocol. If Pool later needs multiple mirrors, delegated signing keys, or stronger rollback/freeze protection, adopt TUF rather than extending an
ad hoc manifest format.

This is intentionally different from remote administration: no SSH access, inbound update endpoint, GitHub account, or developer checkout is required on a
volunteer machine. The update notification is informational; running `pool update` is the owner's explicit approval.

## 5. Current decisions

| Topic | Current decision | Revisit when |
| --- | --- | --- |
| First model | SmolLM2 135M Instruct Q8_0 GGUF at the pinned revision/hash. | Small-model route and range execution work repeatably. |
| First execution | Native tinygrad worker processes. | The process protocol and multi-host route are stable. |
| First sharding | Contiguous layer ranges with stage-local KV. | Measurements show a reason to add another strategy. |
| First proof | Two fixed ranges; a physical two-machine LAN route now works with preloaded weights and streamed chat. | After the performance baseline and recovery tests. |
| Discovery | Central catalog/bootstrap only; direct peer data plane. | Direct connectivity and real peer scale expose operational needs. |
| P2P library | Keep Hivemind/libp2p replaceable behind Pool interfaces. | Prototype measurements select an implementation. |
| Large-pool scheduling | Separate slow, locality-aware range/replica placement from fast per-request route selection over a range-provider DAG. | Multi-pool workload measurements show whether placement objective or route score needs another strategy. |
| Throughput scaling | Route replicas and cross-session batching increase aggregate throughput; fewer stages and lower hop cost target per-chat latency. | Concurrency benchmarks on more than two physical nodes. |
| Pools | Independent pools; users choose one; public and private supported in the product plan. | Abuse, membership, and operator policy implementation. |
| Node roles | Seed, inference worker, client, or combined. | Resource and UX measurements show need for role restrictions. |
| Client API | Local OpenAI-compatible API and small web chat. | Additional client protocols become necessary. |
| Node software updates | CLI notice only; the owner explicitly runs `pool update`, then `pool node start`. Never remotely install or restart volunteer nodes. | Before public volunteer enrollment. |
| Harnesses | Pi/OpenCode connect to the gateway. Qualify structured tool calls separately with a capable model or fixture. | Compatible tool calls and streaming pass conformance checks. |
| Accounting | No token or payment rail in v1; signed contribution accounting can come later. | The service has measured use and a clear unit of contribution. |
| Public correctness | No hard correctness guarantee in v1; clear labels and eventual probabilistic signals. | Validation scheme is measured and its limits are understood. |

## 6. Complete staged roadmap

Stages 1–7 form the first proof. Weight seeding and harness conformance can proceed independently after their prerequisites are ready.

### Stage 0 — Keep the local baseline reproducible (complete)

Preserve the pinned GGUF URL/revision/hash, tinygrad branch/commit, tokenizer behavior, backend selection, context cap, and benchmark/server commands. The
existing whole-model tinygrad server is a local baseline only.

**Gate:** another run loads the same artifact and serves a local completion. This does not claim model quality or distributed execution.

### Stage 1 — Freeze the SmolLM2 manifest (complete)

Extract architecture and layer metadata from the actual artifact/loader. Define initial contiguous ranges and ownership of embeddings, final norm, and output
head, including any shared tensors needed on both endpoint workers. Record tokenizer/template, tensor names, file hash, memory estimates, protocol version,
manifest digest, and tinygrad compatibility.

**Gate:** independent processes agree on the same manifest; wrong artifact hashes and unsupported manifest versions fail before inference.

**Result:** two checker processes produced the same digest for the local pinned file. The checker rejected a same-size file with the wrong hash, an
unsupported manifest version, and a range map with a coverage gap.

### Stage 2 — Define stage/session protocol (complete)

Specify health, load-range, open-session, prefill, decode, close, and cancellation calls. Include model/range identity, request/session/step IDs, position,
shape/dtype, route epoch, and deadlines. Reserve KV capacity from batch/context and release partial reservations when route setup fails. Allow one step in
flight per session. A same-step retry with the same payload returns the recorded result while it is available. A conflicting duplicate, expired result, or
lost worker state triggers an explicit error or session rebuild. Track the last applied position at each worker.

**Gate:** a fake stage handles a lost reply after a state update without applying the step twice. It rejects conflicting duplicates, stale epochs, and invalid
positions, and releases capacity on close and partial setup failure.

**Result:** `PYTHONPATH=src python3 -u -m scripts.demo_stage_protocol` traces a two-range request. Decode step 1 advances position from 3 to 4. Retrying the same step
returns its cached reply at position 4. The demo checks malformed payloads, changed retries, stale epochs, and reservation cleanup on setup failure, close,
cancellation, and expiry. This contract currently runs in one process with synthetic data.

### Stage 3 — Execute ranges in one process (complete)

Implement a selective tinygrad loader and range forward path for two fixed CPU ranges. Preserve masks, positions, prefill/decode, and stage-local KV. Expose
pre-sampling logits in the full-model reference, since the pinned tinygrad forward path returns sampled IDs. Compare logits at matching positions within a
documented tolerance, using the same token history, and compare greedy token IDs. Count shared endpoint tensors in memory estimates.

**Gate:** fixed prompts and several decode steps match the full-model reference. Each stage materializes only its assigned and shared weights. Stage 5
measures the resulting memory savings in separate processes.

**Result:** the fixed token sequence and the text prompt `The capital of France is` each matched all reference logits exactly at the tested positions,
including prefill and four decode steps. Greedy tokens matched at every step. The two ranges selected 86,552,064 and 86,554,368 packed weight bytes,
including the shared embedding/output weights in each range. This uses float32 activations at the in-process boundary. Packed bytes exclude runtime
buffers and KV and are separate from peak process memory.

### Stage 4 — Add an in-process coordinator (complete)

Coordinate route setup, session open, prefill/decode, token sampling, streaming, cancellation, cleanup, and timings across two local stage objects. Retain the
token history and track committed outputs so a replacement session can rebuild KV from the same prefix.

**Gate:** a deterministic request and multiple decode steps pass the coordinator; cancellation and close free every stage session.

**Result:** the [demo](../scripts/demo_coordinator.py) sends prefill and decode through both protocol workers, with float32 activations and logits between
local components. The five greedy tokens match the Stage 3 reference. An early stream close released both live reservations, and a fresh session on
the same loaded weights reproduced the token sequence. Token history lives in the active generation. Route repair comes in Stage 9.

### Stage 5 — Split into local worker processes (complete)

Run two workers and a gateway on one host through the intended versioned protocol over loopback. Use a static route, one request at a time, bounded queues,
deadlines, cancellation, backpressure, health checks, progress leases, and deterministic shutdown. Begin with gateway-relayed activation payloads; use binary
tensor payloads and measure serialization/copy costs.

**Gate:** local-process output matches the in-process reference. On the same workload and backend, record peak load and inference memory per isolated worker
and compare with the whole-model process. Account for weights, KV, temporary buffers, and any mapped GGUF cache separately. Exit and restart release sessions.

**Progress:** `PYTHONPATH=src python3 -u -m scripts.demo_loopback` runs two spawned workers over bounded localhost TCP frames, forwards activations through the gateway,
compares greedy tokens with Stage 4, and reports per-process RSS/high-water/PSS plus 20 ms samples of aggregate PSS. The latest run matched all five tokens.
The first range reached 288,501,760 bytes peak RSS; the final range reached 288,264,192 bytes. Their post-run PSS values were 177,732,608 and 177,077,248
bytes. The gateway plus both workers measured 391,085,056 bytes ready, 436,559,872 bytes peak, and 436,556,800 bytes after inference. On the same prompt
and five-token CPU workload, the full-model process measured 242,290,688 bytes ready PSS, 280,807,424 bytes peak PSS, and 280,804,352 bytes after.
The distributed process group peaked at about 1.55 times the full-model PSS. This includes the gateway and duplicated worker runtimes; the prototype proves
per-worker range loading, not a total host-memory reduction.

The demo reports Q8 source weight bytes, an FP16-equivalent weight estimate, and the full-context FP16 KV budget. The coordinator now reserves KV at the
same size used by tinygrad's two FP16 cache tensors; its previous formula reserved twice that amount. Dynamic inference PSS remains a combined measure of
KV, temporary tensors, runtime allocations, and resident weight pages, so those components are not yet fully separated. The full model has the same PSS
fields and sampling interval for a direct process-level comparison.

`--shards N` now creates N contiguous loopback worker processes, from 1 through one per transformer block. A 30-worker one-block-per-process run with a
one-token prompt and two generated tokens matched the two-range Stage 4 output `[198, 198]`. The 30-worker gateway group measured 1,821,618,176 bytes
ready PSS and 2,003,264,512 bytes peak PSS across 71 samples; after inference it measured 2,003,261,440 bytes. This is a single-host process-count and
route-fan-out result, not evidence for 30 physical devices or a distributed network.

`--verify-failures` triggered a 50 ms client socket timeout during a real stage call and confirmed same-step replay from the worker cache. Cancellation
queued during another timed-out stage call and released its reservation after tinygrad finished the synchronous operation. The worker uses a one-connection
kernel accept backlog. Twelve concurrent health calls during prefill all timed out at 50 ms; the worker recovered and served later calls. Killing the final
worker after one token was committed also released the surviving worker's session, and a replacement worker reproduced the Stage 4 sequence. This verifies
the single-route process proof and its current bounded-backlog behavior. Application-level busy responses and serialization/copy timing remain for the
gateway/performance stages.

### Stage 6 — Build the Pool gateway API (core complete)

Expose `/v1/models`, chat completions, streaming, cancellation, structured errors, and request limits. Apply the exact manifest tokenizer/template and validate
parameters against stage capabilities. Add stable operation keys and request/session/step IDs so ambiguous retries do not create duplicate generations or
streamed tokens. Avoid request content in logs; keep recovery history bounded and in memory.

**Gate:** a plain streamed chat completion goes through the two-process route via the OpenAI-compatible API.

**Progress:** [pool/gateway.py](../src/pool/gateway.py) serves `/v1/models` and JSON or SSE chat completions on loopback. It uses the pinned GGUF tokenizer
and Jinja chat template, bounds body size, validates supported sampling options, limits active generation to one request, and returns structured busy and
validation errors. A curl request streamed `The capital of France is Paris.` through the two workers; a concurrent request received HTTP 429. A client that
closed a stream released the request at the next stage boundary, and a later request succeeded. The first Stage 6 gate passes.

The gateway serves [dashboard.html](../web/dashboard.html) at `/` and reports worker status, PSS, ranges, hardware, and recent timing at `/api/status`. The
page includes a streaming chat panel. A `--route-config` static route shows direct P2P node transport; the central catalog and public/private pool discovery
remain future work. Each node selects its own CPU/GPU backend rather than using the gateway's local VRAM budget control.

The dashboard also lets a local contributor set a VRAM budget. The gateway maps that budget to a contiguous GPU prefix and CPU remainder; zero selects
CPU-only, and route changes require an idle gateway. The summary reports summed worker PSS and the applied VRAM budget. Its secondary label shows
observed GPU use or estimated route use. This budget guides placement rather than enforcing an allocator quota, and the available-budget estimate
reserves 512 MiB of currently free VRAM for other applications.

For direct P2P node routes, the dashboard now offers per-node CPU/GPU selection and a contribution limit. Nodes publish their available hardware and safe
VRAM headroom over the node RPC. Applying a different device reloads that node's fixed model range only after it has no active sessions; the gateway also
blocks new inference while applying the change. The selected contribution is a maximum offer for that fixed range, not reserved VRAM. A range must meet
the estimated minimum GPU budget to run there, and observed VRAM use is shown separately. Old nodes without this RPC remain visible but must be updated
before dashboard configuration is available.

Pi 1.10.0 was verified against the local chat stream with a custom provider and `--no-tools`. The gateway now accepts OpenAI function definitions, normalizes
assistant tool-call history and tool results, and returns declared `<tool_call>{...}</tool_call>` envelopes in JSON and SSE OpenAI shapes. A deterministic
fixture covers tool-call deltas and tool-result round trips. The gateway returns tool requests to the harness and never executes them. The pinned SmolLM2
model is not expected to reliably produce tool calls because its template and training may not support them.

OpenCode 2.3.2 was rerun with its local configuration. It sent a tool-bearing request that the gateway accepted and executed through the worker route;
the CLI then exited with its own `compaction.failed` error. The tool-parameter rejection is fixed, but a complete OpenCode session is not yet verified.
Pi remains verified in chat-only mode.

The initial API supports text and tool-result messages, greedy decoding, and declared function-call envelopes. HTTP idempotency now caches complete JSON and SSE responses by `Idempotency-Key`, with a
canonical request-body fingerprint, a ten-minute sliding TTL, a 128-entry bound, and an 8 MiB response-data budget. Reuse with a different body returns HTTP
409. Running and incomplete requests also return HTTP 409 on retry rather than launching a second generation; streamed responses are replayed from the
bounded in-memory cache, not resumed. Completed cached responses replay even while another request occupies the worker route; an uncached response larger
than the byte budget leaves its key incomplete and non-replayable.
Manual HTTP checks returned byte-identical JSON and SSE bodies on replay and HTTP 409 for a key reused with a changed request. The cache is lost on gateway
restart. A tool-capable model/template and a complete OpenCode session remain to qualify harness tool execution. Worker steps retain internal session and
sequence IDs with idempotent replay.

**Harness follow-up:** resolve the OpenCode `compaction.failed` result and qualify a complete tool loop with a capable model or deterministic fixture.
Keep model/tool execution in the harness; the gateway only translates the request and response protocol.

### Stage 7 — Connect machines on a trusted LAN (complete)

**Progress:** [pool.node](../src/pool/node.py) provides a user-run process that verifies the manifest and artifact, loads one `--range-index`, reports
hardware, and serves stage RPC. The gateway's `--route-config` maps the two manifest ranges to node addresses. The first node accepts token IDs, commits its
local step, and forwards hidden activations directly to the next peer. Final logits return through the peer chain. Mutual TLS is supported, and the one-command
trusted-LAN setup explicitly enables unencrypted development links when a certificate bundle is absent. Each receiver translates remaining time budgets into
its local monotonic clock. Fake-node tests verify prefill/decode ordering and session cleanup. The same route has completed a streamed request across two
physical PCs on Wi-Fi; the gateway/dashboard can be opened from either computer.

Both hosts need the pinned full GGUF on disk. This route is manually configured; it has no catalog, public discovery, automatic model seeding, general NAT
traversal, or automatic route repair. The node client reuses a session-scoped TCP/TLS connection and retries the identical step once after an ambiguous
network failure, using each stage's replay cache. If the peer remains unavailable, the gateway ends the request and closes the route's active sessions.

The LAN proof can use mTLS certificates whose IP subject alternative names match the route JSON or the explicit unencrypted development mode on a trusted
Wi-Fi network. It verifies the data path and user-run node workflow; it does not prove public-internet reachability or a speedup over one GPU.

**Result:** the identical SmolLM2 request streams through two physical machines using a direct worker-to-worker activation hop. The gateway coordinates the
route and the catalog is absent. A measured baseline is recorded in Stage 8.

### Stage 8 — Establish the two-node performance baseline and optimize the hot path (active)

Separate cold-start/setup time, session setup, prefill, steady-state decode, stage service time, inter-node residual, gateway work, bytes transferred, and
memory. Keep model, prompt, token count, device allocation, and warmup/repeat counts fixed when comparing changes. Treat single-chat latency and aggregate
throughput for concurrent chats as separate objectives.

The route benchmark measures the physical two-GPU route and a one-device CUDA:PTX reference with the same range loader. On 2026-12-21, three fixed
workloads used eight output tokens and the same user PCs; the 38-token workload had 20 measured requests, while the 33- and 172-token workloads had 10 each.

| Prompt tokens | Requests | Two-node TTFT p50/p95 | Two-node decode p50 | Two-node overall p50 | Local GPU TTFT p50 | Local GPU decode p50 | Local/two-node decode ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 33 | 10 | 1.249 / 1.388 s | 8.27 tok/s | 3.73 tok/s | 0.968 s | 11.35 tok/s | 1.37x |
| 38 | 20 | 1.335 / 1.409 s | 8.21 tok/s | 3.61 tok/s | 1.039 s | 10.60 tok/s | 1.29x |
| 172 | 10 | 1.565 / 1.725 s | 7.91 tok/s | 3.23 tok/s | 1.222 s | 11.07 tok/s | 1.40x |

The route is currently about 1.3x slower than the local one-GPU reference on these SmolLM2 workloads. For the 38-token workload, stage decode service
medians were 51.9 ms (Node A) and 56.3 ms (Node B), with an estimated 9.0 ms inter-node residual and 0.6 ms gateway residual. Decode time is therefore
mostly stage compute on this two-node pair; adding compression or changing transport before measuring the actual need is unlikely to remove the compute gap.

The estimated prefill inter-node residual was 159 ms p50/233 ms p95 for the 38-token prompt and 146 ms p50/244 ms p95 for the 172-token prompt. The
first-stage activation grew from about 88 KB to 396 KB, but the residual did not grow proportionally. It includes protocol/server work and must not be
interpreted as pure link time or bandwidth. First samples on previously unseen workloads also showed TTFT around 6.6 s before later samples settled near
1.2–1.7 s; worker process startup was not measured, and the cause of this first-use delay still needs an isolated test.

The durable summary is in [the Stage 8 benchmark baseline](notes/benchmark-baseline.md). The raw JSON files were temporary and are no longer part of the
evidence archive; retain a sanitized summary for each future before/after comparison. These 10- and 20-request distributions are better evidence than the
earlier three-run sample, but they are still from one pair of PCs and a short fixed output.

The node protocol already reuses a session-scoped TCP/TLS connection. The working tree now records downstream connect, send, and response-receive timing
separately; regression tests pass, but the currently running first-range process predates that instrumentation. Restart that local node on the updated code,
repeat the same prompts, then isolate first-use/JIT behavior, startup and session setup, and the large-prefill peer-call residual. Preserve the fewest feasible
contiguous stages and balance their compute/link costs. Do not add GPUs or hops to a route that is slower than a local full-model worker when the model fits.

**Gate:** a reproducible benchmark report records the model and manifest digests, hardware, exact non-sensitive prompt or token-sequence hash, startup, first-
token and decode costs, sample count, and p50/p95. Every hot-path change shows before/after results and still matches the deterministic local reference. A
speedup claim must state whether it improves one-chat latency or aggregate throughput. Keep the summary in `roadmap/notes/` rather than relying on `/tmp`.

### Stage 9 — Add content-addressed model-weight seeding (independent setup track)

Split the pinned artifact into fixed-size pieces listed in the manifest. Let seed-only peers serve pieces and workers download directly from seed peers. Verify
each piece and the full hash before atomically publishing a local cache entry; advertise only verified artifacts and ready loaded ranges. Add storage,
bandwidth, and concurrency limits. Keep weight transfer separate from activation RPC and honor redistribution terms. This stage reduces setup friction and
supports model availability; it is not a prerequisite for inference-path speed.

The initial implementation accepts a fixed comma-separated list of seed addresses and downloads independent pieces over at most four concurrent streams. It
retries another listed peer when a source is unavailable or returns a bad piece. This is peer-to-peer artifact distribution, not token-parallel inference; it
does not promise that one download gets faster just because more peers exist. The later directory stage can advertise seed offers and supply that peer list.

**Local gate — passed 2026-12-21:** deterministic tests cover good and corrupt pieces, wrong-model requests, storage limits, atomic cleanup, peer fallback,
unreachable peers, server concurrency, TLS policy, and pinned-manifest verification. The 144,811,072-byte artifact transferred over loopback as 139 pieces,
passed its full hash check, and loaded CPU range `[15, 30)` as ready. The current manifest digest is `2d143bed47cdf85f244da220dfbd7e85541748eabed554e2a8e4f1088816ef37`.

**Physical gate:** run the actual first-use command on the second PC with its model cache absent and one or more seed addresses. It must receive the pinned
artifact, verify it, load its assigned range, and report ready. Keep this gate open until the remote node owner runs that updated command; a synthetic test is
not evidence of a completed second-PC onboarding path.

### Stage 10 — Recover failed stages and repair routes

Begin with fresh sessions and whole-route re-prefill from the original prompt and already generated token IDs. Replay those tokens without resampling or
re-emitting them. Preserve the gateway's sampler state and use a new route epoch. Exercise both a worker exit and a reply lost after the worker applied a step.

Then add bounded per-range activation copies at the gateway. Replay stored inputs into a compatible replacement for the same range. Keep healthy worker
sessions only if their positions and inputs remain consistent with the repaired route. If the history is missing, boundary outputs diverge, or worker state
is uncertain, rebuild the whole route or end the stream with an explicit error.

**Gate:** a worker exit and a lost reply both recover against a deterministic reference without duplicate or skipped stream output. The targeted replay
path also demonstrates recovery on an equivalent replacement without redoing healthy ranges.

### Stage 11 — Add topology-aware model placement and per-request route selection

Implement two Parallax-inspired scheduling loops as separate functions with an explicit Pool interface between them. The paper is a scheduling reference;
its runtime and communication library are not Pool dependencies. Use contiguous range offers as graph nodes, rather than copying Parallax's per-layer graph.

1. **Placement loop (slow control loop):** record compatible peers per model/range, measured memory, backend, format, prefill/decode time, KV capacity,
   reliability, and empirical link locality. Allocate the largest safe contiguous ranges to reduce stage count. Add replicas where they improve route
   availability or aggregate capacity. Prefer locality by measured link cost; use region labels only as a coarse filter.
2. **Request-time router (fast admission loop):** build a range-indexed DAG from ready offers and measured links. An edge is valid only when the next range
   begins exactly where the previous range ends. Find a complete ordered path using separate prefill/decode service costs, transfer time and RTT, queue depth,
   health, compatibility, and KV reservations. Choose one route per request/session and pin it while its KV is live. Use alternates on admission or after a
   verified failure; do not move healthy active sessions.

Use an initial dynamic-programming implementation over a bounded, versioned offer snapshot. Treat memory, protocol, exact model digest, range coverage, and
session KV capacity as hard feasibility constraints; use measured stage and link cost to rank feasible paths. Keep metadata refresh asynchronous; route
selection does not query a central service per token. Joining, replacement, and rebalancing must preserve a ready full route: load and verify a new range,
publish it ready, direct new sessions to it, and only then retire an old provider. Use hysteresis and cooldown before rebalancing healthy ranges. Measure
predicted route cost against observed requests before tuning the score. Keep public catalog traffic metadata-only.

**Gate:** deterministic cases cover missing/overlapping ranges, ties, link changes, slow workers, replicas, joins/leaves, stale leases, and exhausted KV or
worker capacity. Simulated and real offers produce complete routes, route scores reflect measured critical-path cost, and healthy sessions keep their KV state
during placement changes.

### Stage 12 — Add admission control, multi-session scheduling, and batching

Reserve session KV memory up front; track weights, KV, activation buffers, and queued payloads separately. Limit sessions, queued tokens, context, and request
rate; return retryable capacity errors rather than crash. Start with admission, backpressure, and fair scheduling. Then add continuous/microbatch execution of
independent sessions through the stages so stages can stay busy. Keep each session's decode order and KV state isolated. Tune prefill/decode fairness so a long
prompt does not starve ongoing token streams. Batching targets aggregate throughput and must report its effect on TTFT and inter-token latency.

**Gate:** workers report capacity accurately, reject over-budget sessions safely, and release capacity on every exit path. Under a fixed request trace, measure
requests/tokens per second and p50/p95 TTFT/inter-token latency across concurrency levels; each request matches its single-session reference.

### Stage 13 — Add catalog, public/private pools, and dashboard discovery

Advertise signed expiring inference offers separately from weight-piece offers. Include manifest, range, identity, capability, health, heartbeat, and measured
service fields. Allow independent pools for the same model and combined roles. Send the dashboard's selected model and pool to the local gateway. Workers
enforce private pool membership on inference RPCs. Before dispatching tokens, the gateway verifies membership, reachable coverage, and session reservations.
Show model revision, range coverage, replica/backup coverage, compatible peers, selected route and route-score inputs, session progress, queue status, privacy,
and correctness limits as separate facts. Add directory rate limits, reporting/removal, and pool creation abuse controls. Show latency estimates only after
calibration. Keep moderation policy explicit and at a component that can see prompts.

#### Independent product track: owner-approved node updates (implemented)

1. **Keep updates local to the node owner.** Each computer runs its own node CLI. It may check the public Pool repository and print a notice, but must not
   accept update commands from the gateway, dashboard, catalog, or another peer. No project feature requires SSH or remote administration.
2. **Use the public main branch for the current two-PC proof.** The owner runs `pool update` on the node computer. The command requires a clean `main`
   checkout, fetches and fast-forwards to the exact commit it checked, reinstalls the local editable project, and verifies or installs the new tinygrad pin.
   A foreground node is stopped and restarted by its owner; the optional local user service can be stopped and restarted by the command on that same PC.
3. **Preserve node state.** Updates must leave the model cache, saved node identity, range, device, VRAM budget, and logs intact. Code and tinygrad are
   updated on the node PC; prompt and activation traffic remains on the inference path.
4. **Harden the product path after LAN iteration.** Public main is a fast development channel, not a permanent volunteer distribution contract. Before a
   broad volunteer launch, add protocol compatibility checks, staged update and rollback, and a versioned distribution channel that does not require a
   source checkout. Keep owner approval and local restart behavior in that product path too.

**Gate:** both local PCs can be updated by their owners from their own terminals with no remote shell access. A node only prints an update notice until its
owner invokes `pool update`. The update retains the node configuration and model cache, then returns the node to service locally.

**Implementation status (2026-12-21):** `pool setup`, `pool node start`, `pool update --check`, and owner-invoked `pool update` are implemented. The
startup launcher installs the editable CLI once and starts the node through it, so the node can notify its owner about public-main commits. The updater
requires a clean `main` checkout, fast-forwards that same checkout, reinstalls its CLI, and sets up the tinygrad revision pinned by the manifest. It can
restart an optional local systemd user service; an interactive node is stopped and restarted by the local owner. Existing installs need one local pull
before this path is available. The code still updates the checkout and current Python environment in place; staged rollback and protocol compatibility
remain future hardening work.

**Gate:** the dashboard shows why a pool is unavailable and prevents starting a request without a ready route. Private workers reject nonmembers even if
they know peer addresses. Public discovery can be exercised with controlled participants before opening volunteer enrollment. Owner-approved node updates are
already implemented and do not belong to catalog control.

### Stage 14 — Prove internet connectivity before public enrollment

Test the gateway-to-worker and worker-to-worker edges from separate residential networks. Attempt direct connections and define when a separate transport
relay is allowed. Keep relay traffic encrypted end to end between peers. Set bandwidth and connection budgets, score relayed links separately, and surface
unreachable routes and relay use in the dashboard. The catalog continues to publish metadata and bootstrap addresses.

**Gate:** a full streamed request completes across separate residential networks. Exercise the direct path, the configured relay fallback, and rejection
when no permitted path is available. Record connection success, latency, bandwidth, and behavior when a path drops before inviting public volunteers.

### Stage 15 — Optimize transport and add public trust signals

Profile prefill, steady-state decode, and concurrent requests. Measure the logits return and activation transfers before changing head or sampler placement
or adding activation quantization. Compare token/logit behavior with the baseline and report per-chat latency and aggregate throughput separately.
Use measured availability/protocol health for reputation, and consider duplicate routes or sampled validation only as probabilistic fault signals. Measure each
optimization before claiming throughput or correctness improvement.

**Gate:** every optimization has before/after measurements and comparison against the pinned reference model.

## 7. Milestones, exclusions, and next work

| Milestone | Stages | Outcome |
| --- | --- | --- |
| A — local split | 1–4 | Verified two-range SmolLM2 prefill/decode with stage-local KV and an in-process coordinator. |
| B — local distributed protocol | 5–6 | Separate worker processes over loopback serving the Pool API. |
| C — first multi-machine proof | 7 | Plain streamed chat across two LAN machines with fixed ranges and preloaded weights. |
| D — measured hot path | 8 | A repeatable two-node baseline, cost breakdown, and measured latency improvements where the data supports them. |
| E — artifact delivery and resilience | 9–10 | Independent demonstrations of verified P2P weight delivery and recovery from worker or reply loss. |
| F — heterogeneous scheduling | 11–12 | Complete-route placement, admission control, and multi-session aggregate-throughput scheduling. |
| G — public/private pool operation | 13–14 | Catalog, membership, dashboard discovery, and verified cross-network connectivity before public enrollment. |
| H — measured improvements and trust signals | 15 | Benchmark transport choices and qualify probabilistic public-pool health/correctness signals. |

Do not pull WebGPU/browser workers, cross-WAN tensor collectives, arbitrary model architectures, beam-search KV reordering, KV migration, fine-tuning, a token
or payment system, signed contribution settlement, 50 tokens/second, or aggressive continuous rebalancing into the first proof. Reconsider larger models such
as Qwen3 after the small-model route is repeatable and the available hardware supports it.

### Immediate implementation order

1. Stage 9's implementation and full-file loopback gate are complete. Keep the physical clean-cache second-PC onboarding gate open for when its owner runs
   the new command; it is an independent setup check and does not block the core recovery work.
2. Implement Stage 10 recovery against the deterministic reference: whole-route re-prefill after worker loss or ambiguous reply, with no duplicate or skipped
   streamed tokens. Add targeted range replay only after whole-route recovery is verified.
3. Implement Stage 11's pure range-offer scheduler with synthetic offers. Cover stale leases, exhausted capacity, missing/overlapping ranges, slow stages,
   expensive links, and peer churn before enabling live admission-time route selection.
4. Continue Stage 8 profiling when the local node process can be restarted so the new connect/send/receive timing appears. Keep sanitized reports, change one
   hot-path component at a time, then add Stage 12 admission/batching and Stage 13–15 catalog, network, and service-quality work behind their gates.

## 8. Supporting material

- [Detailed implementation sequence](notes/build-roadmap.md)
- [Current findings and architecture decisions](notes/current-findings.md)
- [Distributed inference paper review](notes/dist-inf-paper-review.md)
- [Petals code review](notes/petals-code-review.md)
- [AI Horde review](notes/ai-horde-review.md)
- [Parallax paper review](notes/parallax-paper-review.md)
- [Petals paper notes](notes/petals-paper-notes.md)
- [System architecture visualization](system-map.html)
- [Dashboard mockup](dashboard.html)
- [Architecture visualization](architecture.html)
- [Python packaging flow](https://packaging.python.org/en/latest/flow/)
- [Python console entry points](https://packaging.python.org/en/latest/specifications/entry-points/)
- [TUF specification](https://theupdateframework.github.io/specification/latest/)
