# Pool implementation roadmap

- **Updated:** 2026-12-21
- **Development model:** SmolLM2 135M Instruct Q8_0 GGUF
- **Current focus:** measured two-node hot-path performance
- **Architecture:** tinygrad range workers, direct stage-to-stage inference, and a local OpenAI-compatible gateway

This is the detailed implementation sequence behind [the canonical architecture and roadmap](../architecture-and-roadmap.md). SmolLM2 is a small software-path proof, not a speed stand-in for Qwen, GLM, Kimi, or other large models. Keep the first model and its range map pinned while validating the system.

## Current state

| Area | State | What this proves |
| --- | --- | --- |
| Model and runtime | Pinned SmolLM2 GGUF, manifest, tokenizer support, and pinned tinygrad fork commit | Repeatable local artifact and runtime inputs |
| Range execution | Two tinygrad ranges compare with full-model logits and greedy output; stage-local KV is exercised | The model can be split along its block dimension without changing the checked output |
| Local workers | Coordinator and separate loopback workers run the ranges; tests include ordering, retry, cleanup, and worker loss | Worker protocol and process boundaries behave on one host |
| Gateway | Local OpenAI-compatible API, dashboard, streaming, request validation, idempotency, and Pi chat integration are present | A client can reach the local worker route through the gateway |
| Two-PC route | User-run node processes on two physical PCs completed streamed inference over Wi-Fi using a static route and direct worker forwarding | Real cross-machine execution works; it does not show a speedup for a model that fits on one GPU |
| Benchmark | The physical two-GPU route and a local one-GPU reference have been measured | There is a first cost baseline; the small sample is not yet a stable performance distribution |
| Weight seeding, recovery, dynamic scheduling, catalog | Not implemented | Nodes still need the full GGUF, and routes remain manually configured without automatic recovery or public discovery |

The one-command node setup/update workflow exists. Every owner runs and updates their own node; Pool does not require SSH or remote administration. The current LAN setup can use mTLS or an explicitly insecure development mode on a trusted Wi-Fi network.

## Design boundaries

- The catalog is a future control-plane service for model/pool discovery, expiring offers, and bootstrap. Prompts, hidden activations, and generated text stay out of it.
- The gateway owns the client API, tokenizer/template, sampling, route admission, stream state, and recovery bookkeeping.
- Each stage worker owns a contiguous range and its session-local KV state. Intermediate workers forward hidden activations directly to the next stage.
- Pipeline/layer sharding is the inter-machine design. Tensor or expert parallelism may be evaluated within a trusted low-latency host/group; cross-WAN collectives are not the default.
- Weight distribution is separate from inference. Seeders serve immutable model pieces; inference workers receive prompt-derived activations.
- Public workers can inspect the token IDs and activations they process. A private pool is suitable for sensitive prompts only when its operators and members are trusted.
- Keep model execution behind tinygrad and the range-worker adapter. Hivemind, libp2p, or another networking choice must remain replaceable.
- Use Parallax as a reference for separating slow placement from request-time route selection, not as a runtime dependency. Pool should search over contiguous range offers, not copy a per-layer scheduler literally.

## Ordered implementation plan

### 0. Keep the local baseline reproducible — complete

Keep the pinned model URL/revision/hash, tinygrad revision, backend, context cap, and benchmark command stable. CPU and CUDA:PTX local probes have run, and the local tinygrad server has handled a chat request.

**Gate:** another run loads the same artifact and serves a local completion. This proves reproducibility, not model quality or distributed performance.

### 1. Freeze a SmolLM2 manifest — complete

The [manifest](../../manifests/smollm2-135m-instruct-q8_0.json) pins the exact GGUF artifact and range contract, including the 30 block count, ordered ranges, shared embedding/output tensor, context limit, and artifact hash.

**Gate:** processes reject a wrong artifact or incompatible manifest before inference. The manifest is the shared identity for worker offers and sessions.

### 2. Define the stage and session protocol — complete

The typed contract carries protocol and manifest identity, worker/range identity, route/session/request IDs, sequence position, tensor metadata, deadline, and cancellation state. The fake worker covers stage order, duplicate-step retry, stale requests, session close, and reservations.

**Gate:** deterministic fake workers accept valid calls and clearly reject invalid or stale calls. Changes to this contract require regression tests before live transport use.

### 3. Run model ranges in one process — complete

The tinygrad adapter runs contiguous ranges while preserving positions, prefill/decode behavior, attention state, and each range's KV. The final logits and greedy tokens are compared with a separately loaded full-model reference.

**Gate:** the split path matches reference output across prefill and multiple decode steps, within a recorded numeric tolerance.

### 4. Add an in-process pipeline coordinator — complete

The coordinator opens stage sessions, sequences prefill/decode, samples at the gateway, streams output, and closes reservations. Keep a deterministic reference for process and network tests.

**Gate:** output matches the range reference, and cancellation or errors release every stage session.

### 5. Move stages into local worker processes — complete

Loopback worker processes use the versioned protocol and bounded binary frames. The prototype supports multiple worker processes, including a 30-process experiment, but that experiment measures one-host process and route overhead; it is not evidence about 30 physical nodes.

Keep process memory metrics distinct: RSS is resident memory mapped by a process, PSS apportions shared pages, and neither is GPU VRAM. Report GPU allocation/use separately when available. Do not confuse host-memory measurements with the contributor's VRAM budget.

**Gate:** worker-process output matches the in-process reference; retries after ambiguous replies are idempotent; shutdown and worker failure release surviving sessions.

### 6. Put the Pool gateway in front — core complete

The local API supports `/v1/models`, streamed and non-streamed chat, context/output limits, structured errors, and operation-key replay for completed JSON/SSE responses. The dashboard exposes node hardware and pool-level resource totals. Pi chat mode is verified. A complete OpenCode tool loop still needs a capable model or deterministic fixture; SmolLM2 is not expected to reliably call tools.

The gateway translates declared tool calls but never executes tools. The harness remains responsible for permissions, local tools, and returning tool results. Keep prompt content out of catalog and routine worker logs. Worker VRAM contribution is a placement budget rather than a hard allocator quota.

**Gate:** plain chat and stream replay stay regression-tested. Qualify a full tool loop separately; do not block the distributed inference core on SmolLM2 tool quality.

### 7. Connect two physical machines on a trusted LAN — complete

The node CLI verifies the artifact/manifest, loads one configured range, reports its own hardware, and serves stage RPC. The gateway uses a static route. Activations move directly from the first node to the next; the catalog is absent. Session connections are reused. Each node owner starts and updates their own process.

Both PCs still need the full GGUF on disk. The current route does not provide catalog discovery, peer weight seeding, automatic recovery, general NAT traversal, or public-pool correctness guarantees. mTLS is available; setup can explicitly use an unencrypted development connection on a trusted LAN.

**Gate:** a streamed request across two physical machines matches the deterministic local result and records hardware, route, stage service, payload, and end-to-end timings. This gate has passed. It demonstrates cross-machine inference, not speedup over the one-GPU reference.

### 8. Strengthen the performance baseline and optimize the hot path — active

Keep two objectives separate: (a) one-session TTFT and inter-token latency, and (b) aggregate requests/tokens per second under concurrency. First make the two-node comparison robust; then change only the component shown to dominate.

The strengthened 2026-12-21 run used 20 requests at 38 prompt tokens and 10 requests each at 33 and 172 prompt tokens. Each generated eight tokens and used the same two physical CUDA:PTX workers; the local all-block reference used the same backend. Route p50 TTFT was 1.249 s, 1.335 s, and 1.565 s respectively. Route decode throughput was 8.27, 8.21, and 7.91 tok/s; the local reference reached 11.35, 10.60, and 11.07 tok/s. The distributed route was 1.29–1.40x slower on decode. Full summaries are in Stage 8 of the canonical roadmap; raw reports are in `/tmp/pool-route-benchmark-repeat20.json`, `/tmp/pool-route-benchmark-short.json`, and `/tmp/pool-route-benchmark-long.json` on this machine.

On the 38-token workload, stage decode medians were about 51.9 ms and 56.3 ms, inter-node residual was 9.0 ms, and gateway residual was 0.6 ms. This points to stage compute as most of steady decode time on this pair. Prefill residual was noisy and did not scale with activation bytes from the 33/38-token workloads to 172 tokens, so the estimate cannot be read as pure link bandwidth. First samples for new workload shapes showed about 6.6 s TTFT before subsequent requests dropped to about 1.2–1.7 s; worker process startup was not measured, and this needs an isolated first-use test.

Next work:

1. Preserve fixed model, backend, contribution budgets, prompt token counts, output lengths, warmups, concurrency, and machine state. The first three workloads now provide a more useful baseline; repeat on another day/run to check variation.
2. Isolate first-use/JIT delay from node process startup, model load, and session setup. Determine whether warm shape buckets or another tinygrad execution path can remove first-request delay without making steady decode slower.
3. New optional trace fields separate downstream connect, send, and response-receive time. Restart the local first-range process to activate them, then repeat the same workloads. The response measurement still includes remote worker execution, so subtract its reported service time before estimating transfer/handling overhead; the value is not a pure network timer.
4. Compare more generation lengths and retain p50/p95 for TTFT and inter-token latency. Keep overall tok/s distinct from decode-route tok/s.
5. Apply one measured optimization at a time and compare against the one-GPU local reference and deterministic output. State whether a gain targets one chat or aggregate throughput.

**Gate:** a reproducible report separates setup, TTFT, steady decode, worker service, transfer, and gateway cost; hot-path changes show before/after p50/p95 and preserve reference output. Do not claim the distributed route is faster when it is not.

### 9. Add content-addressed model-weight seeding — independent setup track

Split the pinned artifact into fixed-size pieces described by the manifest. A seed-only peer serves verified pieces; inference workers download directly from seed peers. Verify each piece and the final full-file hash before atomically publishing the cache entry. Advertise a loaded range only after its weights are verified and loaded.

Add storage, upload, bandwidth, and concurrent-download limits. Keep piece traffic separate from activation RPC. Confirm redistribution rights before enabling peers to serve a model. A source-repository download can be a pinned-revision fallback, not an implicit model upgrade.

This stage makes joining a node easier. It does not reduce per-token network hops and is not a prerequisite for an offline scheduler simulator.

**Gate:** an empty second node downloads the exact pinned model from a seed peer, verifies all hashes, loads its range, and becomes ready. Corrupt and partial files never become valid offers.

### 10. Recover failed stages and repair routes

Start with conservative full-route replay: retain original prompt tokens and emitted token IDs, open a fresh route epoch, replay without resampling or re-emitting completed output, and preserve gateway sampling state. Then add bounded per-range activation input history so a compatible replacement can rebuild just the failed range's KV.

Retry only idempotent steps. Reuse an existing worker session only when its route epoch, sequence, and committed inputs are verified. If targeted replay cannot be proven correct, use full re-prefill or return a clear error. Never send activation history to the catalog or routine logs.

**Gate:** test worker exit and lost reply after the worker applied a step. Resume against a deterministic reference without skipped or duplicate tokens. Demonstrate targeted replacement without re-running healthy earlier ranges; retain full re-prefill as fallback.

### 11. Add Parallax-inspired placement and request-time routing

Implement two separately testable scheduler loops. Use range-level offers because Pool assigns contiguous ranges. Do not adopt Parallax's runtime or directly transplant its allocation formula.

1. **Slow placement loop:** decide which compatible workers load each model range and where replicas are useful. Account for available model memory, KV headroom, measured range prefill/decode speed, reliability, and pairwise link performance. Favor few-stage complete routes for single-session latency and useful replicas for route availability or independent-request capacity. Rebalance only on a membership event or persistent measured imbalance; keep a ready route during replacement.
2. **Fast request-time loop:** at admission, build a DAG from ready range offers. Add an edge only when one range ends at the exact start of the next and the workers have a measured or bounded link. Find full manifest coverage in order. Filter first for hard constraints (artifact/protocol compatibility, memory, context/KV capacity, lease and health); then rank feasible routes using measured stage compute, link RTT/transfer, serialization, and queue conditions.
3. **Choose and pin:** select one route per session and pin it while its worker-local KV remains valid. Optimize and report TTFT/prefill and inter-token/decode separately. For new sessions, avoid hot stages where a feasible alternative route exists. Do not move a healthy active session simply because a new route is slightly cheaper.
4. **Measure before tuning:** persist the predicted cost inputs and compare them with observed route timings. Use repeated measurements, freshness limits, and hysteresis so noisy home-network changes do not trigger weight reload churn. Region labels are coarse hints; measured RTT and transfer throughput determine actual route cost.
5. **Scale carefully:** begin with pure functions over a bounded snapshot and deterministic synthetic offers. Simulate missing ranges, overlapping ranges, replicas, stale leases, slow nodes, expensive links, capacity exhaustion, and joins/leaves. Then compare predictions with the existing LAN pair and a small heterogeneous LAN. Do not involve the central catalog per token; it only distributes/bootstrap metadata.

**Gate:** deterministic tests choose only complete legal routes, reflect meaningful changes to stage/link cost and capacity, and remain stable under small noisy changes. Simulated and physical runs report route score inputs and measured outcomes; healthy active sessions retain valid KV through placement changes.

### 12. Add admission control, multi-session scheduling, and batching

Reserve KV and bounded transient capacity before admitting a request. Report model weights, KV, temporary buffers, and queued payloads separately. Limit sessions, queued tokens, context, request rate, and per-peer concurrency. Return a clear retryable capacity error rather than overcommit a worker.

Add fair scheduling before continuous/microbatch execution. Then batch independent sessions where the tinygrad range runtime supports it, preserving per-session order and KV ownership. Tune prefill/decode fairness so large prompts do not starve active decode streams.

Batching and replicas target aggregate throughput. Measure their effects on TTFT and inter-token p50/p95 instead of assuming they improve individual chats.

**Gate:** reservations release on success, cancellation, timeout, worker exit, and gateway restart. Under a fixed request trace, report requests/tokens per second and p50/p95 TTFT/inter-token latency at multiple concurrency levels; outputs match single-session references.

### 13. Add catalog, public/private pools, and dashboard discovery

Publish signed, expiring offers for inference ranges separately from weight pieces. Keep fields to model/revision/manifest, range, peer identity, capabilities, protocol, health, lease, and bounded measured service data. Do not publish prompts or activations. Allow multiple independent pools for one model; the user chooses the pool. A node may seed, serve, use, or combine roles.

The gateway verifies selected-pool membership, full reachable range coverage, leases, and capacity before accepting a request. Private workers reject nonmembers at the RPC boundary. Apply directory rate limits, pool creation controls, report/removal flows, and clearly labeled public-pool privacy and correctness limits. Show coverage, replicas/backups, selected route and score inputs, health, queue/capacity, and request progress as separate facts. Only show latency estimates after calibration.

The directory does not moderate request content while it remains metadata-only. If a gateway or pool applies prompt moderation, disclose which component sees the prompt. Public prompts can be read by route workers; signed identity and matching weight hashes do not prove correct inference.

**Gate:** multiple pools can advertise the same model independently; the dashboard selects one pool, and the gateway refuses requests without compatible full coverage or valid private membership. Controlled participants can use the directory before any open public enrollment.

### 14. Prove internet connectivity before public enrollment

Test gateway-to-worker and worker-to-worker connections across separate residential networks. Measure direct path success and behavior behind NAT/firewalls. Define a permitted encrypted relay fallback only after deciding who can operate it and how route costs and limits are exposed. Keep relayed links distinct from direct links in scheduling and dashboard state.

**Gate:** a full streamed request works across separate networks with direct and configured fallback paths. Test disconnect/reconnect and report availability, latency, bandwidth, and failure behavior. Do not open broad volunteer enrollment before this gate.

### 15. Optimize transport and add public trust signals

Use the Stage 8/11 measurements to decide whether activation serialization, bandwidth, logits return, or stage compute is limiting. Evaluate payload compression or quantization only when transfer is material; compare logits/greedy output and end-to-end cost. Consider endpoint-head placement only after measuring the trade between worker and gateway compute/weight needs.

Use measured availability and protocol behavior for reputation. Duplicate execution and sampled validation can be probabilistic fault signals, not correctness proofs. Keep public correctness guarantees explicit and avoid presenting identity, uptime, or an artifact hash as proof that inference was executed faithfully.

**Gate:** each change shows before/after single-session and aggregate results, and records any output deviation against the pinned model reference.

## Independent product track: owner-approved node updates

The `pool setup`, node launcher, `pool update --check`, and owner-invoked `pool update` paths exist independently of the catalog and scheduler. A node owner must approve updates locally; no gateway, catalog, or peer can install or restart worker software. The current updater works from a clean public-main checkout and preserves node configuration and model cache. It can restart an optional local user service.

Before broad volunteer enrollment, add protocol compatibility enforcement, a versioned distribution contract, staged install, and rollback. Keep local owner approval and local restart behavior. This hardening is product readiness work, not a prerequisite for current two-PC iteration.

## Milestones and scope boundaries

| Milestone | Stages | Outcome |
| --- | --- | --- |
| A — local split | 0–4 | Verified two-range SmolLM2 execution and in-process route |
| B — local distributed path | 5–6 | Separate workers, deterministic retries, and local OpenAI-compatible gateway |
| C — LAN proof | 7 | Physical two-PC direct activation route; complete |
| D — hot-path performance | 8 | Stable measurements and evidence-led per-session improvements; active |
| E — usable node distribution and resilience | 9–10 | Seeded model files and safe stage/route recovery |
| F — heterogeneous scheduling | 11–12 | Range placement, route choice, admission, and aggregate concurrency |
| G — public/private pool | 13–14 | Discovery, membership, dashboard route selection, and cross-network proof |
| H — public service quality | 15 plus release hardening | Measured transport improvements and honestly labeled trust signals |

Keep WebGPU/browser workers, cross-WAN tensor collectives, arbitrary model families, KV migration, fine-tuning, crypto payments, signed contribution settlement, and a 50 tokens/second promise out of the current proof. Revisit larger targets after this route and scheduler are repeatable on hardware appropriate for them.

## Immediate implementation order

1. Keep Stage 9's physical clean-cache gate open for the second PC. Its implementation and full-file loopback range load pass; the remote owner can run the
   new first-use command when ready. This independent setup check must not block core work.
2. Implement Stage 10 recovery against the deterministic reference. Rebuild a whole route after worker loss and lost replies before attempting targeted range
   replay.
3. Keep the Stage 11 scheduler pure and deterministic while Stage 10 is developed. Validate synthetic offers and measured cost predictions; enable live
   admission-time routing only after recovery and route compatibility tests pass.
4. Complete the Stage 8 live trace check when the local node owner can restart it, then make one measured hot-path change at a time. Follow with Stage 12
   admission/batching and Stage 13–15 catalog, network, and service-quality gates.

## Related notes

- [Canonical architecture and roadmap](../architecture-and-roadmap.md)
- [Current architecture findings](current-findings.md)
- [Parallax paper review](parallax-paper-review.md)
- [Distributed inference paper review](dist-inf-paper-review.md)
- [Petals code review](petals-code-review.md)
- [AI Horde repository review](ai-horde-review.md)
