# Parallax paper review

**Reviewed:** 2026-12-21
**Paper:** [Parallax: Efficient LLM Inference Service over Decentralized Environment](https://arxiv.org/abs/2509.26182)
**Version reviewed:** arXiv v1, submitted 2025-09-30
**Project repository:** [GradientHQ/parallax](https://github.com/GradientHQ/parallax)

## Recommendation

Use Parallax as the main reference for Pool's future placement and request-routing scheduler. Do not adopt its scheduler implementation or runtime as a dependency. The useful architectural idea is to separate slow model-range placement from fast request-time path selection, and to make both decisions from measured heterogeneous compute and link costs.

Pool already has the right basic unit for that design: an immutable model manifest with contiguous range boundaries, plus workers that advertise a specific range. The scheduler can therefore use a range-level DAG instead of copying Parallax's per-layer graph literally.

## What the paper contributes

Parallax splits scheduling into two phases:

1. **Model allocation:** place contiguous layer slices on heterogeneous GPUs, creating model replicas while considering available memory, compute, link bandwidth, and pipeline stage count. Its allocation heuristic favors fewer stages for latency and more replicas for serving independent requests. A water-filling step balances compute time across stages in a pipeline.
2. **Request-time pipeline selection:** build a layer-indexed DAG of compatible copies and use dynamic programming to select a complete path. Node costs represent observed GPU execution time; edge costs represent measured link latency. A selected path is pinned for the request.

The scheduler also distinguishes local changes from global rebalancing. Joining or leaving workers updates the candidate set, and broad reallocation is reserved for loss of full model coverage or substantial persistent imbalance.

## Evidence and limits

The paper reports an evaluation on seven provisioned machines across multiple data centers: five RTX 5090 systems and two RTX 4090 systems, with about 10 ms average inter-machine latency. It evaluates Qwen3-32B with public workload traces. The paper reports up to 3.6x throughput and 3.2x lower latency relative to its decentralized baseline, with averages of 1.58x and 1.66x respectively.

The scheduler-cost experiment goes up to 256 GPUs. That is evidence that the described search was inexpensive in the paper's simulated scheduler evaluation; it is not a 256-node end-to-end inference result. The physical testbed is also much more capable and stable than arbitrary home machines, so these results do not establish performance or availability for thousands of public volunteer devices.

The paper is an arXiv preprint. Treat its results as useful evidence, not an independent guarantee that the same gains transfer to Pool. The repository currently uses Lattica for P2P communication and SGLang/vLLM or MLX for inference; it is not a tinygrad stage runner that Pool can plug in directly.

## Pool decisions

### Adopt

- Keep placement and request routing as separate loops. Placement runs on membership changes or a measured rebalancing trigger; request routing runs when a new session is admitted.
- Build the route graph from compatible, ready contiguous range offers. Connect an offer to another only when the ranges are consecutive and together cover the manifest in order with no gaps or overlap.
- Measure stage prefill and decode service time separately. Estimate each edge from actual RTT, payload size, transfer throughput, and serialization cost. GPU name and geographic region are hints, not route scores.
- Include worker queue, KV capacity, current health, protocol/model compatibility, and link measurements in feasibility and route cost.
- Keep an admitted session pinned to its route while worker-local KV is live. Route around unavailable or slow alternatives for new sessions; change an active route only through verified recovery.
- Prefer fewer stages when the model fits, and use replicas to create alternate routes or serve independent requests. Replicas and batching target aggregate throughput; they do not remove the sequential stages from one decode step.
- Preserve a complete ready route during placement changes. Load and verify a replacement, publish it as ready, direct new sessions to it, and retire an old offer only after it is safe.

### Adapt

- Use a range-indexed DAG rather than a per-layer DAG because Pool workers advertise contiguous block ranges. The graph has one node per ready range offer and an edge from range A to range B only when B starts at A's exclusive end.
- Start with bounded dynamic programming over a snapshot of offers and links. Use a small deterministic simulator and synthetic topologies to verify coverage, route choice, churn behavior, and scheduler cost before scaling the candidate set.
- Run placement less frequently than route selection. Add hysteresis and cooldowns so noisy benchmarks or temporary Wi-Fi changes do not reload model weights repeatedly.
- Use link locality measurements instead of copying a region-first rule. Region metadata can prune impossible or clearly expensive candidates, but measured transfer and RTT decide among feasible routes.
- Keep live prompt and activation data off the catalog. Exchange route offers, leases, health, and bounded performance metadata only; the actual inference data remains on the selected peer path.

### Defer

- Do not copy Parallax's allocation dynamic program, water-filling formula, DHT, or runtime before Pool has enough measured offers to show they fit its workload.
- Do not add WAN tensor/expert collectives as the general pool strategy. Keep those experiments inside a fast, trusted local group.
- Do not rebalance a healthy active session simply because another route scores slightly better. KV ownership and replay correctness make active route migration a separate recovery problem.
- Do not treat the paper's 256-GPU scheduling measurements as proof of internet-scale node discovery, NAT traversal, churn, or public-pool correctness.

## Implementation order for Pool

1. Finish repeatable two-node profiling and identify the real hot-path costs before changing route behavior.
2. Complete verified peer weight seeding and stage recovery as separate capabilities; neither is a prerequisite for the scheduler's first offline simulation.
3. Define a versioned range-offer and link-measurement snapshot using fields Pool already exposes or can measure.
4. Implement pure placement and route-search functions with deterministic tests. Start with fixed, synthetic offers; explicitly cover missing ranges, replicas, slow stages, high-cost edges, capacity exhaustion, stale leases, and worker joins/leaves.
5. Integrate admission-time route selection into the gateway, retaining the selected route and its cost breakdown for the session.
6. Compare predicted route cost with repeated physical runs on the existing two-node pair and later a small heterogeneous LAN. Tune the model only from observed error.
7. Add catalog discovery and controlled multi-pool tests after the local scheduler contract is stable. Add broader internet connectivity and public enrollment gates separately.

The canonical implementation order and current status live in [architecture-and-roadmap.md](../architecture-and-roadmap.md). The detailed phase plan is in [build-roadmap.md](build-roadmap.md).

## Sources

- Tong et al., [Parallax, arXiv:2509.26182](https://arxiv.org/abs/2509.26182) and [HTML paper](https://arxiv.org/html/2509.26182v1)
- [GradientHQ/parallax repository](https://github.com/GradientHQ/parallax)
