"""Measure a live Pool route with fixed prompts and token counts."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import sys
from time import monotonic_ns
from typing import Any

from pool.model import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path, check_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE = ROOT / ".node-certs" / "lan-route.json"
MIB = 1024 ** 2

def percentile(values: list[float], percent: float) -> float | None:
  if not values:
    return None
  ordered = sorted(values)
  index = max(0, min(len(ordered) - 1, int((len(ordered) * percent + 99) // 100) - 1))
  return ordered[index]

def summarize(values: list[float]) -> dict[str, float | int | None]:
  if not values:
    return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
  return {"count": len(values), "min": min(values), "mean": statistics.fmean(values), "p50": statistics.median(values),
          "p95": percentile(values, 95), "max": max(values)}

def summarize_rate(values: list[float]) -> dict[str, float | int | None]:
  if not values:
    return {"count": 0, "min": None, "mean": None, "p05": None, "p50": None, "max": None}
  return {"count": len(values), "min": min(values), "mean": statistics.fmean(values), "p05": percentile(values, 5),
          "p50": statistics.median(values), "max": max(values)}

def rate_ratio(reference: float | None, distributed: float | None) -> float | None:
  if reference is None or distributed is None or distributed <= 0:
    return None
  return reference / distributed

def _run(route: Any, prompt_ids: tuple[int, ...], token_count: int) -> dict[str, Any]:
  events = []
  generated = []
  token_times = []
  started = monotonic_ns()
  for token in route.generate(prompt_ids, token_count, stop_token_id=None, on_event=events.append):
    generated.append(token)
    token_times.append((monotonic_ns() - started) / 1_000_000)
  elapsed_ms = (monotonic_ns() - started) / 1_000_000
  step_ms = sum(event.elapsed_ms for event in events)
  decode_steps = [event.elapsed_ms for event in events if event.operation == "decode"]
  return {"wall_ms": elapsed_ms, "first_token_ms": token_times[0] if token_times else None,
          "prefill_route_ms": next((event.elapsed_ms for event in events if event.operation == "prefill"), None),
          "decode_route_tokens_per_second": (len(decode_steps) * 1000 / sum(decode_steps)) if sum(decode_steps) else None,
          "tokens_per_second": len(generated) * 1000 / elapsed_ms if elapsed_ms else None,
          "nonstep_overhead_ms": max(0.0, elapsed_ms - step_ms), "generated_tokens": generated,
          "generated_count": len(generated), "events": events}

def _brief_sample(sample: dict[str, Any]) -> dict[str, Any]:
  return {key: value for key, value in sample.items() if key != "events"}

def _single_device_benchmark(gguf: Path, manifest: dict[str, Any], digest: str, device: str,
                             prompt_ids: tuple[int, ...], token_count: int, warmups: int, repeats: int) -> dict[str, Any]:
  from pool.runtime import InProcessCoordinator, _stage_worker, cpu_specs, load_ranges
  from tinygrad import Context, Device

  with Context(DEV=device):
    load_started = monotonic_ns()
    local_device = Device.DEFAULT
    Device[local_device]
    spec = cpu_specs(manifest, digest, 1)[0]
    model_range = load_ranges(gguf, (spec.start_block, spec.end_block), spec.max_context, local_device)[0]
    worker = _stage_worker(model_range, spec)
    reference = InProcessCoordinator((worker,))
    load_ms = (monotonic_ns() - load_started) / 1_000_000
    initial = _run(reference, prompt_ids, token_count)
    warmed = [_run(reference, prompt_ids, token_count) for _ in range(warmups)]
    measured = [_run(reference, prompt_ids, token_count) for _ in range(repeats)]
  return {"device": device, "model_load_ms": load_ms, "initial_sample": _brief_sample(initial),
          "warmups": [_brief_sample(sample) for sample in warmed], "samples": [_brief_sample(sample) for sample in measured],
          "summary": {"wall_ms": summarize([sample["wall_ms"] for sample in measured]),
            "first_token_ms": summarize([sample["first_token_ms"] for sample in measured]),
            "tokens_per_second": summarize_rate([sample["tokens_per_second"] for sample in measured]),
            "decode_route_tokens_per_second": summarize_rate([sample["decode_route_tokens_per_second"] for sample in measured
              if sample["decode_route_tokens_per_second"] is not None])}}

def _stage_analysis(runs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[float]]]:
  stages: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
  peer_residuals: dict[str, list[float]] = defaultdict(list)
  gateway_residuals: dict[str, list[float]] = defaultdict(list)
  for run in runs:
    for event in run["events"]:
      timings = event.stage_timings
      for timing in timings:
        stages[timing.range_id][event.operation].append(timing)
      if not timings:
        continue
      first = timings[0]
      gateway_residuals[event.operation].append(max(0.0, event.elapsed_ms - first.service_ms - first.downstream_rtt_ms))
      if len(timings) > 1:
        downstream = sum(timing.service_ms + timing.downstream_rtt_ms for timing in timings[1:])
        peer_residuals[event.operation].append(max(0.0, first.downstream_rtt_ms - downstream))
  report = {}
  for range_id, operations in stages.items():
    report[range_id] = {}
    for operation, timings in operations.items():
      report[range_id][operation] = {"samples": len(timings), "service_ms": summarize([timing.service_ms for timing in timings]),
        "downstream_rtt_ms": summarize([timing.downstream_rtt_ms for timing in timings]),
        "downstream_transport_ms": {
          "connect": summarize([timing.downstream_connect_ms for timing in timings if timing.downstream_rtt_ms > 0]),
          "send": summarize([timing.downstream_send_ms for timing in timings if timing.downstream_rtt_ms > 0]),
          "receive": summarize([timing.downstream_receive_ms for timing in timings if timing.downstream_rtt_ms > 0]),
        },
        "input_bytes_per_step": summarize([float(timing.input_bytes) for timing in timings]),
        "output_bytes_per_step": summarize([float(timing.output_bytes) for timing in timings]),
        "total_input_bytes": sum(timing.input_bytes for timing in timings),
        "total_output_bytes": sum(timing.output_bytes for timing in timings)}
  return report, peer_residuals, gateway_residuals

def _memory_snapshot(workers: tuple[Any, ...]) -> dict[str, Any]:
  snapshots = {}
  for worker in workers:
    try:
      snapshots[worker.spec.address.range_id] = worker.memory_usage()
    except Exception as error:
      snapshots[worker.spec.address.range_id] = {"error": str(error)}
  return snapshots

def _health_report(workers: tuple[Any, ...], probes: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  nodes, latencies = [], defaultdict(list)
  for worker in workers:
    health = worker.health()
    use_session_probe = worker._session_health_available is True
    for _ in range(probes):
      started = monotonic_ns()
      if use_session_probe:
        worker.session_instance()
      else:
        health = worker.health()
      latencies[worker.spec.address.range_id].append((monotonic_ns() - started) / 1_000_000)
    nodes.append({"node_id": worker.node_id, "range_id": worker.spec.address.range_id,
      "blocks": [worker.spec.start_block, worker.spec.end_block], "device": worker.device,
      "hardware": worker.hardware, "contribution_bytes": worker.gpu_contribution_bytes,
      "loaded": health.loaded, "control_probe": "session-health" if use_session_probe else "full-health fallback"})
  return nodes, {key: summarize(values) for key, values in latencies.items()}

def _render_prompt(tokenizer: Any, prompt: str, raw_prompt: bool) -> tuple[int, ...]:
  if raw_prompt:
    return tuple(tokenizer.encode(prompt))
  from pool.gateway import PoolGateway

  template = PoolGateway.build_template(tokenizer)
  rendered = template.render(messages=[{"role": "user", "content": prompt}], tools=None, tool_choice=None,
    parallel_tool_calls=True, add_generation_prompt=True, preserve_thinking=True)
  return tuple(tokenizer.encode(rendered))

def _print_summary(label: str, values: list[float], unit: str = "ms") -> None:
  report = summarize(values)
  if not report["count"]:
    print(f"  {label}: n/a")
    return
  print(f"  {label}: p50={report['p50']:.2f} {unit}, p95={report['p95']:.2f} {unit}, "
        f"min={report['min']:.2f}, max={report['max']:.2f} (n={report['count']})")

def _print_rate_summary(label: str, values: list[float]) -> None:
  report = summarize_rate(values)
  if not report["count"]:
    print(f"  {label}: n/a")
    return
  print(f"  {label}: p50={report['p50']:.2f} tok/s, min={report['min']:.2f}, max={report['max']:.2f} "
        f"(n={report['count']})")

def _format_memory(value: Any) -> str:
  if not isinstance(value, int):
    return "n/a"
  return f"{value / MIB:.1f} MiB"

def _execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
  if args.tokens < 1 or args.warmup < 0 or args.repeats < 1 or args.health_probes < 1:
    parser.error("--tokens and --repeats must be positive; --warmup must be nonnegative; health probes must be positive")
  if bool(args.tls_ca) != bool(args.tls_cert) or bool(args.tls_ca) != bool(args.tls_key):
    parser.error("--tls-ca, --tls-cert, and --tls-key must be provided together")
  if args.tls_ca and args.allow_insecure_lan:
    parser.error("--allow-insecure-lan cannot be combined with TLS")
  if not args.tls_ca and not args.allow_insecure_lan:
    parser.error("provide TLS options or --allow-insecure-lan for a trusted development LAN")
  try:
    os.environ["DEV"] = "CPU"
    digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.gateway import _node_route, _node_tls_context
    from pool.node import NodeClient
    from tinygrad.llm.gguf import gguf_parse
    from tinygrad.llm.tokenizer import SimpleTokenizer

    tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(args.gguf)[0])
    prompt_ids = _render_prompt(tokenizer, args.prompt, args.raw_prompt)
    tls_context = _node_tls_context(args.tls_ca, args.tls_cert, args.tls_key)
    route = _node_route(args.route_config, manifest, digest, NodeClient, tls_context, args.allow_insecure_lan)
    workers = tuple(route.workers)
    if len(prompt_ids) + args.tokens - 1 > route.max_context:
      parser.error(f"prompt ({len(prompt_ids)} tokens) plus output exceeds the {route.max_context}-token context")
    nodes, control_rtt = _health_report(workers, args.health_probes)
    before_memory = _memory_snapshot(workers)
    print(f"Pool route benchmark | {manifest['model_id']} | model {digest[:12]}")
    print(f"route={args.route_config} | prompt_tokens={len(prompt_ids)} | generated_tokens={args.tokens} | "
          f"warmups={args.warmup} | repeats={args.repeats}")
    print("workers:")
    for node in nodes:
      hardware = node["hardware"].get("name", "unknown hardware")
      print(f"  {node['node_id']} {node['range_id']} blocks={node['blocks'][0]}:{node['blocks'][1]} "
            f"device={node['device']} hardware={hardware}")
    print("control RPC latency (not an inference RTT):")
    for range_id, values in control_rtt.items():
      report = values
      node = next(value for value in nodes if value["range_id"] == range_id)
      print(f"  {range_id} {node['control_probe']}: p50={report['p50']:.2f} ms p95={report['p95']:.2f} ms")
    print("worker VRAM contribution budgets:")
    for node in nodes:
      budget = node["contribution_bytes"]
      print(f"  {node['range_id']}: {budget / MIB:.1f} MiB" if isinstance(budget, int) else f"  {node['range_id']}: not reported")

    print("initial route sample (JIT/cache may already be warm):", flush=True)
    initial = _run(route, prompt_ids, args.tokens)
    initial_text = tokenizer.decode(initial["generated_tokens"])
    print(f"  wall={initial['wall_ms']:.2f} ms, first token={initial['first_token_ms']:.2f} ms, "
          f"overall={initial['tokens_per_second']:.3f} tok/s, text={initial_text!r}", flush=True)
    for index in range(args.warmup):
      sample = _run(route, prompt_ids, args.tokens)
      print(f"warmup {index + 1}/{args.warmup}: wall={sample['wall_ms']:.2f} ms, "
            f"overall={sample['tokens_per_second']:.3f} tok/s", flush=True)
    measured = []
    for index in range(args.repeats):
      sample = _run(route, prompt_ids, args.tokens)
      measured.append(sample)
      print(f"repeat {index + 1}/{args.repeats}: wall={sample['wall_ms']:.2f} ms, "
            f"first={sample['first_token_ms']:.2f} ms, overall={sample['tokens_per_second']:.3f} tok/s, "
          f"decode={sample['decode_route_tokens_per_second'] if sample['decode_route_tokens_per_second'] is not None else 0:.3f} tok/s")
      print(f"  tokens={sample['generated_tokens']} text={tokenizer.decode(sample['generated_tokens'])!r}")

    stage_report, peer_residuals, gateway_residuals = _stage_analysis(measured)
    all_runs = [initial, *measured]
    wall_values = [sample["wall_ms"] for sample in measured]
    first_values = [sample["first_token_ms"] for sample in measured if sample["first_token_ms"] is not None]
    tps_values = [sample["tokens_per_second"] for sample in measured]
    decode_values = [sample["decode_route_tokens_per_second"] for sample in measured
                     if sample["decode_route_tokens_per_second"] is not None]
    overhead_values = [sample["nonstep_overhead_ms"] for sample in measured]
    print("\nsteady-state summary:")
    _print_summary("whole request wall time", wall_values)
    _print_summary("time to first token", first_values)
    _print_rate_summary("overall throughput", tps_values)
    _print_rate_summary("decode-route throughput", decode_values)
    _print_summary("session + coordinator overhead", overhead_values)
    print("per-stage measurements:")
    if not stage_report:
      print("  unavailable: route workers do not return stage timing metadata yet")
    for range_id, operations in stage_report.items():
      for operation, values in operations.items():
        timing = values["service_ms"]
        print(f"  {range_id} {operation}: service p50={timing['p50']:.2f} ms p95={timing['p95']:.2f} ms "
              f"input={values['total_input_bytes']:,} B output={values['total_output_bytes']:,} B "
              f"(samples={values['samples']})")
      transport = values["downstream_transport_ms"]
      if transport["send"]["count"]:
        print(f"    downstream RPC: connect p50={transport['connect']['p50']:.2f} ms, "
              f"send p50={transport['send']['p50']:.2f} ms, response wait p50={transport['receive']['p50']:.2f} ms")
    for operation in ("prefill", "decode"):
      _print_summary(f"estimated {operation} inter-node RPC residual (compute and protocol overhead included)",
                     peer_residuals.get(operation, []))
      _print_summary(f"estimated {operation} gateway RPC/sampling residual", gateway_residuals.get(operation, []))
    print("memory snapshots (outside timed runs):")
    after_memory = _memory_snapshot(workers)
    for worker in workers:
      range_id = worker.spec.address.range_id
      before, after = before_memory.get(range_id, {}), after_memory.get(range_id, {})
      print(f"  {range_id}: PSS {_format_memory(before.get('pss_bytes'))} → {_format_memory(after.get('pss_bytes'))}; "
            f"GPU VRAM {_format_memory(before.get('gpu_vram_bytes'))} → {_format_memory(after.get('gpu_vram_bytes'))}")
    local_reference = None
    if args.reference_device:
      try:
        local_reference = _single_device_benchmark(args.gguf, manifest, digest, args.reference_device, prompt_ids,
                                                   args.tokens, args.warmup, args.repeats)
        summary = local_reference["summary"]
        decode_rate = summary["decode_route_tokens_per_second"]["p50"]
        decode_text = f"{decode_rate:.2f} tok/s" if decode_rate is not None else "n/a"
        print(f"single-device all-block Pool worker ({args.reference_device}; load excluded from samples):")
        print(f"  model load={local_reference['model_load_ms']:.1f} ms; "
              f"overall p50={summary['tokens_per_second']['p50']:.2f} tok/s; "
              f"decode p50={decode_text}; "
              f"first-token p50={summary['first_token_ms']['p50']:.2f} ms")
        if any(sample["generated_tokens"] != measured[0]["generated_tokens"] for sample in local_reference["samples"]):
          print("  WARNING: local single-device greedy tokens differ from the distributed route")
      except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        local_reference = {"device": args.reference_device, "error": str(error)}
        print(f"single-device reference failed: {error}")
    comparisons = None
    if local_reference is not None and "summary" in local_reference:
      comparisons = {
        "single_device_vs_distributed_overall_rate": rate_ratio(local_reference["summary"]["tokens_per_second"]["p50"],
                                                                summarize_rate(tps_values)["p50"]),
        "single_device_vs_distributed_decode_rate": rate_ratio(
          local_reference["summary"]["decode_route_tokens_per_second"]["p50"], summarize_rate(decode_values)["p50"]),
      }
      overall_ratio, decode_ratio = (comparisons["single_device_vs_distributed_overall_rate"],
                                     comparisons["single_device_vs_distributed_decode_rate"])
      overall_text = f"{overall_ratio:.2f}x" if overall_ratio is not None else "n/a"
      decode_text = f"{decode_ratio:.2f}x" if decode_ratio is not None else "n/a"
      print("single-device / two-node speed ratios (above 1.0 means the single device is faster):")
      print(f"  overall={overall_text} decode={decode_text}")
    report = {"model_id": manifest["model_id"], "manifest_digest": digest, "route_config": str(args.route_config),
      "prompt_tokens": len(prompt_ids), "generated_tokens_requested": args.tokens, "warmups": args.warmup,
      "repeats": args.repeats, "workers": nodes, "control_rpc_ms": control_rtt,
      "initial_sample": _brief_sample(initial), "samples": [_brief_sample(sample) for sample in measured],
      "summary": {"wall_ms": summarize(wall_values), "first_token_ms": summarize(first_values),
        "tokens_per_second": summarize_rate(tps_values), "decode_route_tokens_per_second": summarize_rate(decode_values),
        "nonstep_overhead_ms": summarize(overhead_values)}, "stage_timings": stage_report,
      "estimated_inter_node_rpc_residual_ms": {operation: summarize(values) for operation, values in peer_residuals.items()},
      "gateway_rpc_sampling_residual_ms": {operation: summarize(values) for operation, values in gateway_residuals.items()},
      "memory_before": before_memory,
      "memory_after": after_memory, "single_device_reference": local_reference, "speed_ratios": comparisons}
    if args.json_output:
      args.json_output.parent.mkdir(parents=True, exist_ok=True)
      args.json_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
      print(f"JSON report: {args.json_output}")
    if len(all_runs) > 1 and any(sample["generated_tokens"] != all_runs[0]["generated_tokens"] for sample in all_runs[1:]):
      print("WARNING: greedy output changed between runs; check node/model revisions and numerical stability")
    return 0
  except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
    print(f"benchmark failed: {error}", file=sys.stderr)
    return 1
  finally:
    for worker in locals().get("workers", ()):
      worker.shutdown()

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE)
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--route-config", type=Path, default=DEFAULT_ROUTE)
  parser.add_argument("--tls-ca", type=Path)
  parser.add_argument("--tls-cert", type=Path)
  parser.add_argument("--tls-key", type=Path)
  parser.add_argument("--allow-insecure-lan", action="store_true", help="use only on a trusted development LAN")
  parser.add_argument("--prompt", default="Reply with exactly the word OK.")
  parser.add_argument("--raw-prompt", action="store_true", help="tokenize the prompt without the chat template")
  parser.add_argument("--tokens", type=int, default=8, help="exact greedy decode count; EOS is ignored")
  parser.add_argument("--warmup", type=int, default=1)
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--health-probes", type=int, default=5)
  parser.add_argument("--reference-device", help="also benchmark the full model on one device, for example CUDA:PTX")
  parser.add_argument("--json-output", type=Path)
  return _execute(parser.parse_args(), parser)

if __name__ == "__main__":
  raise SystemExit(main())
