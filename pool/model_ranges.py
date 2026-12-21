"""Selective device loading and forward execution for the pinned SmolLM2 GGUF."""

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from pathlib import Path

from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import getenv
from tinygrad.llm.gguf import gguf_parse, gguf_shard
from tinygrad.llm.model import Linear, Transformer, TransformerBlock, TransformerConfig

WeightEntry = tuple[Tensor, tuple[int, ...], int]

class ModelRange:
  """One contiguous range with its own weights and one session's KV state."""

  def __init__(self, config: TransformerConfig, entries: dict[str, WeightEntry], start: int, end: int, device: str = "CPU"):
    self.block_range = (start, end)
    self.config = config
    self.device = device
    self.blk = [TransformerBlock(config) for _ in range(start, end)]
    if start == 0:
      self.token_embd = nn.Embedding(config.vocab_size, config.dim)
    if end == config.num_blocks:
      self.output_norm = nn.RMSNorm(config.dim, config.norm_eps)
      self.output = Linear(config.dim, config.vocab_size, bias=False)

    # Resolve the tied head before selecting packed bytes. Both endpoints load the shared tensor for their own operation.
    sources = {name: name for name in nn.state.get_state_dict(self)}
    for name in sources:
      if name.startswith("blk."):
        _, index, suffix = name.split(".", 2)
        sources[name] = f"blk.{start + int(index)}.{suffix}"
      elif name == "output.weight" and name not in entries:
        sources[name] = "token_embd.weight"
    selected = {name: entries[name] for name in sources.values()}
    self.stored_weight_bytes = sum(entry[0].shape[0] for entry in selected.values())
    decoded = gguf_shard(selected, ("CPU",))
    decoded = {name: (weight.cast(dtypes.half) if getenv("HALF", 1) else weight).to(device)
               for name, weight in decoded.items()}
    nn.state.load_state_dict(self, {name: decoded[source] for name, source in sources.items()}, verbose=False, realize=False)
    self.position = 0
    self.batch_size = None

  def new_session(self, max_context: int) -> "ModelRange":
    """Clone the pristine block objects and share their read-only weight modules."""
    if self.position or not 0 < max_context <= self.config.max_context:
      raise ValueError("a new session requires a pristine range and a supported context")
    session = copy(self)
    session.config = replace(self.config, max_context=max_context)
    session.blk = [copy(block) for block in self.blk]
    for block in session.blk:
      block.config = session.config
    return session

  def __call__(self, stage_input: Tensor, start_pos: int) -> Tensor:
    first = self.block_range[0] == 0
    if stage_input.device != self.device or stage_input.ndim != (2 if first else 3):
      raise ValueError(f"expected {self.device} token IDs [B,T] or hidden states [B,T,D] for this range")
    if first and stage_input.dtype != dtypes.int32:
      raise ValueError("the embedding range requires int32 token IDs")
    if not first and (stage_input.shape[-1] != self.config.dim or stage_input.dtype != dtypes.float32):
      raise ValueError("this range requires float32 hidden states with the model's hidden width")
    batch, length = stage_input.shape[:2]
    if not batch or (self.batch_size is not None and self.batch_size != batch):
      raise ValueError("the range uses a fixed nonempty batch for its session")
    if start_pos != self.position or not 0 < length <= self.config.max_context - start_pos:
      raise ValueError(f"expected position {self.position} and input within the context limit")
    x = self.token_embd(stage_input).float() if first else stage_input
    for block in self.blk:
      x, _, _ = block(x, (start_pos,))
    if self.block_range[1] == self.config.num_blocks:
      x = self.output(self.output_norm(x[:, -1:]))[:, -1]
    x.realize()  # Apply this range's cache writes before handing off its output.
    self.position += length
    self.batch_size = batch
    return x

def _checkpoint(gguf: Path, max_context: int) -> tuple[TransformerConfig, dict[str, WeightEntry]]:
  kv, entries = gguf_parse(gguf)
  if kv.get("general.architecture") != "llama" or kv.get("general.basename") != "smollm2":
    raise ValueError("the selective loader supports the pinned SmolLM2 architecture")
  if not 0 < max_context <= kv["llama.context_length"]:
    raise ValueError("max context must fit the model context limit")
  dim, heads = kv["llama.embedding_length"], kv["llama.attention.head_count"]
  head_dim = dim // heads
  config = TransformerConfig(
    num_blocks=kv["llama.block_count"], dim=dim, hidden_dim=kv["llama.feed_forward_length"], n_heads=heads,
    n_kv_heads=kv["llama.attention.head_count_kv"], norm_eps=kv["llama.attention.layer_norm_rms_epsilon"],
    vocab_size=len(kv["tokenizer.ggml.tokens"]), head_dim=head_dim, v_head_dim=head_dim, rope_theta=kv["llama.rope.freq_base"],
    rope_dim=kv["llama.rope.dimension_count"], rope_interleave=True, max_context=max_context,
  )
  return config, entries

def load_range(gguf: Path, start: int, end: int, max_context: int, device: str = "CPU") -> ModelRange:
  config, entries = _checkpoint(gguf, max_context)
  if not 0 <= start < end <= config.num_blocks:
    raise ValueError("invalid block range")
  return ModelRange(config, entries, start, end, device)

def load_ranges(gguf: Path, boundaries: tuple[int, ...], max_context: int, device: str = "CPU") -> list[ModelRange]:
  config, entries = _checkpoint(gguf, max_context)
  if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != config.num_blocks:
    raise ValueError("range boundaries must cover the whole model")
  if any(start >= end for start, end in zip(boundaries, boundaries[1:])):
    raise ValueError("range boundaries must be strictly increasing")
  return [ModelRange(config, entries, start, end, device) for start, end in zip(boundaries, boundaries[1:])]

def load_reference(gguf: Path, max_context: int) -> Callable[[Tensor, int], Tensor]:
  model, _ = Transformer.from_gguf(gguf, max_context=max_context, realize=False)

  def logits(tokens: Tensor, start_pos: int) -> Tensor:
    # Use the stock full-model loader and forward order, stopping before temperature and sampling.
    hidden = model.token_embd(tokens).float()
    for block in model.blk:
      hidden, _, _ = block(hidden, (start_pos,), tokens=tokens)
    return model.output(model.output_norm(hidden[:, -1:]))[:, -1].realize()

  return logits
