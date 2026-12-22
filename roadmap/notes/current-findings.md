# Pool project: current findings

**Status:** current findings and architectural decisions
**Updated:** 2026-12-21
**Tinygrad checkout:** `tylerguest/tinygrad`, branch `pool-smollm-tokenizer`, commit `df612c65cf4d501e8aecb664144c0277926bb266`, based on `master` commit `6ab64e55a`

This note consolidates decisions and research gathered so far. The [canonical roadmap](../architecture-and-roadmap.md) records implementation status; this
note separates design findings from code that has already been built.

## 1. Product and project goal

Pool is a Petals-inspired system for distributed LLM inference using volunteer machines. Contributors host model-weight ranges and run inference work; users select a model and a pool through a dashboard.

The first goal is to prove that one small model can run across **2–4 native worker machines**. SmolLM2 135M is the development and first distributed-proof model because it fits the available compute. The early milestone is a working end-to-end request, not a tokens-per-second target. Larger models such as Qwen3 0.6B come after the small model path is repeatable and hardware is available.

### Current v1 choices

- Native worker process first. Browser/WebGPU workers can be considered later.
- Development and first proof model: SmolLM2 135M Instruct Q8_0 GGUF, pinned in `scripts/probe_model.py` for CPU-friendly bring-up. Use the same model through local range splitting, worker processes, and the first multi-machine proof.
- Later scale-up candidate: Qwen3 0.6B. Verify the exact checkpoint, quantization, license, and pinned-tinygrad support only after the SmolLM2 path is complete.
- Public and private pools can exist from v1.
- Anyone may create or seed a public pool; the directory needs basic abuse controls.
- A user chooses a particular pool. Multiple independent pools may host the same model.
- A node may seed weights, serve inference, use a pool as a client, or combine roles.
- A local OpenAI-compatible API and a small web chat are the initial user interfaces.
- No crypto token in v1. Signed contribution accounting can be considered later.

### Agent harness as a client

Pool should also be usable as a model provider for coding-agent harnesses such as Pi and OpenCode. The harness remains the agent: it owns the conversation loop, local file/shell tools, tool permissions, and tool-result handling. Pool provides the model inference endpoint. When the model requests a tool, the harness runs that tool locally and sends the result back in the next model request; Pool workers do not get direct access to the user's project files.

The integration boundary should be the local OpenAI-compatible API, configured with a Pool gateway base URL and a model ID selected from the Pool catalog. Avoid requiring a Pool-specific Pi/OpenCode plugin for the first integration. Pi supports custom OpenAI-compatible models/providers through its model configuration, and OpenCode supports explicitly configured OpenAI-compatible providers. [Pi model configuration](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/models.md), [OpenCode custom providers](https://opencode.ai/docs/providers)

For coding harnesses, “OpenAI-compatible” should include reliable streaming and tool/function-call requests and responses, not only plain text completion. The gateway should expose a stable model ID and useful context/output limits; a `/v1/models` response is helpful for discovery, while explicit harness config can work before that exists. Local API keys may be placeholders if the harness requires a credential field; they are not Pool authentication by themselves.

Harness requests can include source code and tool output. Public pool workers handling those requests can see that prompt content and derived activations. Keep sensitive coding sessions on a trusted private pool.

## 2. Control plane and data plane

### Control plane

The central catalog is acceptable as a discovery and bootstrap service. It lists models and independent pools, records short-lived peer advertisements, and helps a client construct a route with complete layer coverage.

Peer advertisements should include at least:

- Model ID, exact revision, format/quantization, and protocol compatibility.
- Contiguous block range(s) the peer can serve.
- Hardware/backend, available memory, measured service time, and network observations.
- Signed peer identity, health/heartbeat state, and an expiring lease.

The catalog must not receive prompts, hidden activations, or generation outputs. The Hivemind DHT/RPC design is a candidate for discovery and peer communication, but should sit behind a replaceable networking interface. Its remote expert implementation is PyTorch-oriented, so it is not a tinygrad inference runtime by itself. [Hivemind DHT docs](https://github.com/learning-at-home/hivemind/blob/master/docs/user/dht.md), [Hivemind remote experts](https://learning-at-home.readthedocs.io/en/1.1.1/modules/client.html)

### Data plane

The target data path carries inference directly between peers. The first local worker prototype may route activations through the gateway as a simple baseline:

1. The local API gateway validates the request, applies the model chat template, tokenizes, and chooses a route for the session.
2. Token IDs go to the first stage, which runs embeddings and its assigned initial blocks.
3. Each stage passes the hidden activation directly to the next stage. A parallel copy of each stage input/output is available to the gateway for recovery.
4. The final stage runs the last blocks, final normalization, and output projection, then returns logits to the gateway sampler.
5. The sampler chooses a token, streams it to the user, and sends the next token ID to the first stage for decode.

For iterative decoding, a session should stay pinned to compatible stage peers so their per-layer KV caches remain usable. The gateway keeps bounded, in-memory history of inputs sent to each range so a replacement can rebuild just that range's KV state. If that history is unavailable or incompatible, full re-prefill from retained token history is the fallback. The prompt and activations are visible to peers that process them.

Petals is the main architectural reference for hosting Transformer blocks on separate servers and forming temporary pipeline routes. Its paper also describes inference over the Internet and hidden-state transfer. [Petals paper](https://arxiv.org/abs/2209.01188), [Petals overview](https://research.yandex.com/blog/petals-decentralized-inference-and-finetuning-of-large-language-models)

## 3. GPU sharding model

The proposed Pool split is **pipeline/layer sharding**:

- Assign each worker one or more **contiguous Transformer block ranges**.
- Include embeddings/token embedding normalization at the first stage and final normalization/output head at the last stage.
- Put boundaries where a worker's memory and measured performance support them. Do not assume equal layer counts are optimal.
- Treat stage labels such as A, B, and C and ranges like `0…k`, `k+1…m`, and `m+1…end` as illustrative. The model manifest defines the real map.
- Keep replica workers for the same range as failover or added capacity. Replicas can raise pool throughput across independent requests, but do not shorten one request's sequential stage path.

Each decode token still traverses all stages in sequence. End-to-end latency depends on compute and transfer time at every stage; the slowest stage and WAN links tend to dominate. Pipeline sharding is primarily a way to fit a model across machines and serve more work. Batching independent requests can improve aggregate utilization after the basic route works.

Tensor parallelism splits operations within layers and requires coordination between devices. Keep it inside a worker host or a tightly connected cluster if useful; do not make cross-WAN tensor collectives the v1 design. [Hugging Face parallelism guide](https://huggingface.co/docs/transformers/v4.55.4/en/perf_infer_gpu_multi)

## 4. Tinygrad findings

### What tinygrad provides

- `Tensor.shard()` distributes tensor dimensions over a tuple of devices. This is a useful building block for multi-device work. [Tensor API](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/tensor.py#L2036)
- The tinygrad LLM CLI's `--shard` option is documented as a **tensor-parallel device count**. Its model loaders build a device tuple from the default backend's device ordinals. [LLM CLI](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/llm/cli.py#L612)
- The model class stores Transformer blocks in `self.blk`, maintains block-local attention/KV state, and its current `forward()` loops through the complete block list before applying the output head and sampling. [Transformer implementation](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/llm/model.py#L1180)
- The latest checkout includes LLM paths for GGUF and selected Hugging Face checkpoints, quantization handling, and tests for local tensor-parallel behavior. The `from_hf` loader currently has model-specific constraints; model support should be verified against the exact target checkpoint.
- Tinygrad documents a WebGPU backend. That means tinygrad can target WebGPU in supported setups; it does not itself create a distributed browser-worker protocol. [Runtime backends](https://github.com/tinygrad/tinygrad/blob/master/docs/runtime.md#webgpu)

The first local probe loaded the pinned SmolLM2 GGUF weights but failed when the GGUF tokenizer metadata named the `smollm` pre-tokenizer, which the base checkout did not recognize. Commit `36b982d61` on `pool-smollm-tokenizer` adds that preset's byte-level split rules. Commit `df612c65c` adds localhost-only binding to tinygrad's LLM server. The probe selects tinygrad's backend through `DEV=CPU` (not `DEVICE=CPU`) and reads the pinned commit in [`tinygrad.lock`](../../tinygrad.lock).

The benchmark has run on CPU and CUDA:PTX, and the tinygrad OpenAI-compatible server has served a local chat request with Jinja2 installed in the project's `.venv`. These runs prove local execution and API plumbing only. Tinygrad's server loads and executes the full model in one process; it is not the Pool stage runtime.

### What Pool has and what remains

Pool now has a tinygrad adapter for the pinned SmolLM2 range map, stage-local session state, prefill/decode operations, worker processes, direct LAN stage
forwarding, and an OpenAI-compatible gateway. The existing protocol and model tests establish this one-model path. `Tensor.shard()` and tinygrad's `--shard`
remain tensor-parallel features; they are not the Pool layer pipeline.

Stage 9 now implements verified model-piece seeding with fixed peer lists, bounded piece concurrency, and retries to another source. Its code and full pinned-
model loopback test pass; the physical clean-cache second-PC onboarding gate remains open. The remaining core runtime work is bounded failure recovery,
multi-session admission/batching, and dynamic route selection. Some model families have cross-layer state, loops, recurrent state, shared caches, or
MoE/token-dependent behavior. Supporting arbitrary models and range maps is harder than splitting this simple Transformer, so keep the next scheduler work on
the pinned manifest and add model families only behind their own tests.

### New remote and RDMA code in the pulled revision

The December 20 pull added/updated lower-level remote-device and RDMA code. It can expose remote PCI devices and submit compiled work through tinygrad's remote runtime. The RDMA path depends on specialized compatible hardware and registered memory; the checked code identifies a specific BNXT device family. These are potentially useful runtime/transport pieces for appropriate hosts, but they do not provide Pool's public directory, worker identity, model-block service, session routing, KV migration, or fault recovery. [Remote device support](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/system.py), [remote runtime](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/remote.py), [RDMA implementation](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_rdma.py), [copy path selection](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/codegen/hcq2.py)

**Working conclusion:** use tinygrad as the per-worker compute engine. Build Pool's layer-stage API, routing, activation transport, session state, and recovery around it. Evaluate tinygrad's remote/RDMA paths later as optional backends, not as the system architecture.

## 5. Model artifacts and worker process

### Model manifest

The manifest is the source of truth for:

- Model identifier, immutable revision, architecture, tokenizer/template revision.
- Block count and exact ordered range map, including embeddings and output head ownership.
- Weight format, dtype/quantization, per-file size, and cryptographic hashes.
- Worker protocol and runtime compatibility.

Peers fetch/seed weight files independently and verify hashes before loading. Hash verification proves the downloaded bytes match the manifest; it does not prove that a peer executed the inference correctly.

Keep artifact transfer separate from the inference data plane. A seed-only peer serves immutable model files or content-addressed pieces; an inference worker serves a loaded range and receives prompt-derived activations. Petals' current loader downloads block files from Hugging Face and caches them locally; its source mentions BitTorrent/IPFS as possible alternate loading methods but does not implement peer-to-peer weight seeding. See [the Petals code review](petals-code-review.md).

### Worker process

The current native worker can verify the pinned artifact, load a selected range, report hardware, serve stage RPC, and forward activations directly to the next
peer. Remaining worker capabilities include:

- Detect a supported device/backend and report available memory and capabilities.
- Let its owner set a maximum VRAM contribution; keep explicit headroom for the OS and other applications.
- Fetch and verify its configured shard files.
- Load the tinygrad block range and expose a narrow, versioned RPC interface.
- Keep per-session cache/state local to its range.
- Publish heartbeats and measured service/transfer statistics.
- Support seed, serve, and client roles without requiring every node to be a public server.

Start with one worker process per host and one tested backend. Avoid one process/context per layer on one GPU; assign it a contiguous range and use measured
stage latency to balance ranges across peers. Multiple GPUs on one host can be an optional later configuration using tinygrad's tensor-parallel support within
one worker process per physical device.

## 6. Routing, session state, and failure handling

The scheduler should choose one healthy peer per required range and form a full ordered route. Score candidates using compatibility, memory headroom, recent stage time, health, and link measurements. Keep backup peers for each range where available.

KV cache is local to each stage worker and session. The Petals distributed inference paper adds a second cache at the client: historical inputs sent to each stage. Pool should use that idea so a replacement can rebuild one stage's KV state without replaying healthy earlier stages. If a stage peer drops:

1. Mark the peer unhealthy after a timeout/heartbeat failure.
2. Use a replica only if it has compatible session state.
3. Otherwise open a compatible replacement stage and replay the gateway's saved inputs for that range to rebuild its KV state.
4. If stage-input history is missing or incompatible, rebuild the route and re-prefill from retained token history.
5. Resume streaming after the new route is synchronized, with safeguards against duplicate output.

Keep stage-input history in gateway memory, scope it to active sessions, apply explicit size/context limits, and expire it on close. This history contains prompt-derived data and must not go to the catalog or routine logs. Re-prefill is the fallback when targeted stage replay cannot be verified. See [the distributed inference paper review](dist-inf-paper-review.md).

For a future heterogeneous pool, use two scheduling loops rather than one global decision on every token. A slow placement loop decides which compatible
workers load each range and where replicas help; a request-time router chooses a complete route from current ready offers and pins it while worker KV is
live. Start with a bounded range-offer DAG and measured stage/link costs. Parallax is the primary scheduling reference, but its per-layer DAG, allocation
formula, DHT, and inference runtime are not direct dependencies for Pool; see [the Parallax paper review](parallax-paper-review.md).

## 7. Privacy, correctness, and trust

- Public-pool users should send only prompts they are willing to expose to the peers on the selected route. Those peers receive prompt-derived activations as well as assigned token data.
- Private pools are for sensitive prompts only when their operators and members are trusted. “Private” membership is not cryptographic secrecy from the workers.
- Public inference correctness has no hard guarantee in v1. Signed peer identity, basic reputation, transparent pool labeling, and later spot checks can help, but none alone proves every computation.
- Syft/SyftBox may inspire identity, policy, consent, and audit concepts. It is not a direct inference sharding runtime and does not hide activations from peers executing the layers. [SyftBox overview](https://syftbox-documentation.openmined.org/get-started)

## 8. Performance expectations

Track separately:

- Per-stage prefill and decode time.
- Activation bytes, serialization/compression time, and link latency/throughput.
- KV/cache memory and context utilization.
- Route changes, peer timeouts, cold starts, and re-prefill cost.
- Aggregate completed requests/tokens as well as per-request latency.

More volunteer GPUs can supply missing weight capacity or add replicas. They do not automatically make one chat faster. Prioritize complete routes, compatible workers, stable sessions, and stage timings before optimizing aggregate tokens per second.

Autoregressive decoding sends each token sequentially through the route. Additional stage transitions and high network latency can lower one-chat token rate. Assign the largest safe contiguous ranges to reduce transitions; treat replicas and batching as aggregate capacity improvements after the single-session path works.

## 9. Networking and related projects

- **Hivemind:** a candidate for peer discovery, expiring metadata, and RPC patterns. Keep it replaceable, and verify the chosen release/runtime details before adopting it. The tinygrad computation and Pool worker protocol remain Pool responsibilities.
- **Petals:** primary design reference for Internet-scale block hosting, chained remote inference, stage-input recovery, and measured route repair. Its current code does not provide P2P model-weight seeding.
- **AI Horde:** active crowdsourced inference service and a useful reference for worker capability declarations, job leases, idempotent API retries, queue visibility, and public-service operations. It sends each full generation to one compatible worker; it is not a layer-sharding runtime. See [the AI Horde review](ai-horde-review.md).
- **Syft/SyftBox:** possible source of governance and policy ideas; not the layer-sharding/data-plane implementation.
- **Central catalog:** accepted for discovery/bootstrap only. Prompt and activation data stay on the peer route.

Open networking questions include NAT traversal, direct peer connection establishment, when a relay is needed, transport authentication/encryption, tensor serialization, activation compression, flow control, and behavior under asymmetric or unreliable uplinks.

## 10. Suggested build sequence

The staged implementation plan, including concrete work and exit gates, is in [the Pool implementation roadmap](build-roadmap.md). The local range split,
coordinator, process protocol, gateway, and two-machine LAN route are implemented. Stage 8 has a repeated, instrumented benchmark baseline; its new trace fields
still need a local node restart to appear in live measurements. Stage 9 has passing deterministic and full-file loopback checks, with the remote clean-cache
startup gate still open. Next, implement Stage 10 recovery, then the Parallax-inspired range scheduler and admission-time route choice, followed by batching
and catalog/public-network work. Do not treat replicas as a single-chat speedup or make a throughput claim without separating per-chat latency from aggregate
service capacity.

## 11. Current open decisions

- Extract and record the exact SmolLM2 block/tensor map and define the first range manifest.
- Decide whether Pool needs a minimal range-execution API in tinygrad or can implement the stage adapter around the pinned model internals.
- Decide the stage RPC wire format and activation compression policy.
- Define bounded gateway retention for per-stage activation history and its replay/compatibility check after worker loss.
- Choose the first discovery/RPC implementation after checking current Hivemind fit and maintenance.
- Measure the trade-off between Pool's worker-owned embedding/output head and the Petals client-owned endpoint layers.
- Specify public pool creation limits, abuse reports, and directory moderation.
- Decide how public-pool content moderation can work without sending prompt text through the central catalog. Rate limits and identity can stay control-plane-only; content checks require a component that sees the prompt.
- Define the gateway's operation-key and stage-step retry behavior before exposing the public API.
- Decide when to add signed contribution accounting; no token is planned for v1.
- Define measurable acceptance for the 2–4 machine proof without making an early TPS promise.

## Sources and related notes

- [Petals paper](https://arxiv.org/abs/2209.01188)
- [Distributed inference paper review](dist-inf-paper-review.md) for stage-input recovery, route selection, load balancing, and security ideas
- [AI Horde repository review](ai-horde-review.md) for worker matching, leases, queue visibility, and idempotent API recovery
- [Parallax paper review](parallax-paper-review.md) for range placement, request-time route selection, evaluation scope, and Pool-specific adaptations
- [Petals overview](https://research.yandex.com/blog/petals-decentralized-inference-and-finetuning-of-large-language-models)
- [Hugging Face: distributed inference](https://huggingface.co/docs/transformers/v4.55.4/en/perf_infer_gpu_multi)
- [Hivemind DHT](https://github.com/learning-at-home/hivemind/blob/master/docs/user/dht.md)
- [SyftBox](https://syftbox-documentation.openmined.org/get-started)
- [tinygrad repository](https://github.com/tinygrad/tinygrad) — local checkout reviewed at `6ab64e55a` on 2026-12-20
- Existing project notes: [`notes/petals-paper-notes.md`](petals-paper-notes.md), [distributed inference paper review](dist-inf-paper-review.md), and [Petals code review](petals-code-review.md)
- Existing project visuals: [`system-map.html`](../system-map.html), [`architecture.html`](../architecture.html), [`dashboard.html`](../dashboard.html)
- Implementation sequence: [`notes/build-roadmap.md`](build-roadmap.md)
