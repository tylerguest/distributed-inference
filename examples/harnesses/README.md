# Pi and OpenCode examples

These examples target the Pool gateway at `http://127.0.0.1:8001/v1`. Pi 1.10.0 was verified for text-only, greedy streaming with tools disabled.
OpenCode v2.3.2 still sends a nonempty `tools` array despite `capabilities.tools: false`, so the current gateway rejects it. Its config is a scaffold for
the later tool-call milestone, not a working setup yet.

Start the gateway first:

```bash
.venv/bin/python -u -m pool.gateway --host 127.0.0.1 --port 8001 --shards 1 --gpu-workers 1 --gpu-device CUDA:PTX
```

Run Pi with an isolated config directory:

```bash
pool_pi_config="$(mktemp -d)"
cp examples/harnesses/pi-models.json "$pool_pi_config/models.json"
pi --agent-dir "$pool_pi_config" --offline --provider pool --model smollm2-135m-instruct-q8_0 \
  --system-prompt "Reply briefly." --thinking off --no-session --no-tools --mode json --print "Say hello briefly." \
  | jq -r 'select(.type == "turn_end") | .message.content[]? | select(.type == "text") | .text'
```

OpenCode scaffold for later tool-call support:

```bash
cp examples/harnesses/opencode.pending.jsonc opencode.jsonc
```

The files use a dummy local API key because the current gateway does not authenticate requests. Do not copy it to a public endpoint.
