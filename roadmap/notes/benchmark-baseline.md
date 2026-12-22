# Two-node performance baseline

**Captured:** 2026-12-21  
**Model:** SmolLM2 135M Instruct Q8_0, manifest digest `fc0c5107460807f191acbac75c4883b6c232520c16fbf3cea5b0ea019154e72f`  
**Route:** Node A `[0, 15)` on NVIDIA GeForce GTX 1050 Ti; Node B `[15, 30)` on NVIDIA GeForce GTX 1050; both use `CUDA:PTX`  
**Reference:** all 30 blocks on Node A's GTX 1050 Ti with the same range loader  

Each sample generated exactly 8 greedy tokens. Warmup samples were excluded from the summaries. These short runs used one physical pair and establish a local
comparison point; they do not predict performance on other hardware or larger pools.

| Prompt tokens | Warmups | Measured runs | Route TTFT p50 / p95 | Route decode p50 | Route overall p50 | Local GPU TTFT p50 | Local GPU decode p50 | Local / route decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 33 | 1 | 10 | 1.249 / 1.388 s | 8.27 tok/s | 3.73 tok/s | 0.968 s | 11.35 tok/s | 1.37x |
| 38 | 2 | 20 | 1.335 / 1.409 s | 8.21 tok/s | 3.61 tok/s | 1.039 s | 10.60 tok/s | 1.29x |
| 172 | 1 | 10 | 1.565 / 1.725 s | 7.91 tok/s | 3.23 tok/s | 1.222 s | 11.07 tok/s | 1.40x |

The route was 1.29–1.40x slower per decode token than the one-GPU reference. For the 38-token run, median stage decode service times were 51.94 ms on Node A
and 56.33 ms on Node B. The estimated inter-node residual was 8.99 ms p50 / 12.22 ms p95; gateway residual was 0.59 ms p50. Decode was mostly worker compute
on this pair.

For prefill, the estimated inter-node residual was 158.9 ms p50 / 233.2 ms p95 at 38 tokens and 146.0 ms p50 / 244.0 ms p95 at 172 tokens. The first-stage
activation grew from 87,552 bytes to 396,288 bytes, while the residual did not grow proportionally. The residual includes protocol and server work, so it is
not a direct network measurement.

The first sample on two previously unseen prompt shapes took about 6.6–6.7 seconds to first token; later samples were near 1.2–1.7 seconds. Worker startup
was not included or isolated. The exact prompt text was not retained; only prompt token counts are available, so reproduce future measurements with an
explicit non-sensitive fixed prompt or token sequence and record its hash.

The raw JSON files were temporary files under `/tmp` and are not part of the evidence archive. This summary preserves the reported distributions. The
manifest digest above predates adding Stage 9 piece hashes; that change produced a new manifest digest for the same pinned model weights, so nodes must agree
on the exact manifest bytes before opening a route.

The benchmark's downstream connect/send/receive fields were added after these runs. Their live values require restarting the local Node A process before
repeating the workload. The route owners can apply that restart when they are ready; benchmark tooling does not restart owner-run nodes.
