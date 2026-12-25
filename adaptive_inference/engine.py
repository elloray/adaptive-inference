"""Offline, single-device dense Qwen2 path. No imports of torch at package import."""
from pathlib import Path
from threading import Lock
from time import perf_counter_ns as now

from .hardware import HardwareProfiler, resources
from .models import inspect_model


class Engine:
    def __init__(self, model=None, *, devices="auto", jit=False, memory_budget="auto",
                 page_tokens=None, max_graphs=4):
        self.path = Path(model).expanduser().absolute() if model is not None else None
        if devices == "auto":
            devices = ["cpu"]
            self.reason = "CPU reference default until calibration is available"
        else:
            self.reason = "explicit request"
        if devices not in (["cpu"], ["gpu"]):
            raise ValueError("whole-model execution currently supports ['cpu'] or ['gpu'] (torch MPS)")
        if jit and devices != ["cpu"]:
            raise ValueError("experimental JIT currently requires CPU FP32")
        if memory_budget != "auto" and (type(memory_budget) is not int or memory_budget < 1):
            raise ValueError("memory_budget must be auto or a positive byte count")
        if page_tokens is not None and (type(page_tokens) is not int or page_tokens <= 0):
            raise ValueError("page_tokens must be positive")
        if type(max_graphs) is not int or max_graphs <= 0:
            raise ValueError("max_graphs must be positive")
        self.device = "cpu" if devices == ["cpu"] else "mps"
        self.jit, self.budget = jit, memory_budget
        self.page_tokens, self.max_graphs = page_tokens, max_graphs
        self.model = self.pool = None
        self._load_lock = Lock()
        self.last = {}

    def profile(self, **kwargs):
        return HardwareProfiler().profile(**kwargs)

    def load(self):
        with self._load_lock:
            if self.model is not None:
                return
            if self.path is None:
                raise ValueError("a local model path is required")
            info = inspect_model(self.path)
            if not info["eligible"]:
                raise ValueError(info["reason"])
            available = resources()["available_bytes_estimate"]
            if self.budget == "auto":
                if not isinstance(available, int):
                    raise ValueError("unknown available memory, supply memory_budget in bytes")
                budget = available // 2
            else:
                budget = self.budget
            if info["bytes"] >= budget:
                raise MemoryError("checkpoint exceeds memory budget before loading")
            import torch
            from transformers import AutoTokenizer, Qwen2ForCausalLM
            from .attention import GraphPool, PageBudget
            if self.device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("torch MPS unavailable")
            start = now()
            tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True,
                                                      trust_remote_code=False, use_fast=True)
            model, diagnostics = Qwen2ForCausalLM.from_pretrained(
                self.path, local_files_only=True, use_safetensors=True, dtype="auto",
                output_loading_info=True, attn_implementation="eager")
            if any(diagnostics.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError("checkpoint keys do not match Qwen2")
            if not tokenizer.is_fast:
                raise ValueError("streaming requires a fast tokenizer")
            if self.jit and model.dtype != torch.float32:
                raise ValueError("JIT validation currently covers FP32 only")
            size = sum(t.nbytes for t in model.parameters())
            if size >= budget:
                raise MemoryError("materialized parameters exceed memory budget")
            self.kv_budget = PageBudget(budget - size)
            self.tokenizer = tokenizer
            self.model = model.eval().to(self.device)
            if self.device == "mps":
                torch.mps.synchronize()
            self.pool = GraphPool(limit=self.max_graphs) if self.jit else None
            self.load_ns = now() - start
            self.parameter_bytes = size

    def session(self, batch=1):
        self.load()
        return Session(self, batch)

    def warmup(self, prompt):
        return self.generate(prompt, max_new_tokens=2, stream=False)

    def generate(self, prompt, max_new_tokens=16, stream=True):
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        chunks = self._stream(prompt, max_new_tokens)
        return chunks if stream else "".join(chunks)

    def _stream(self, prompt, count):
        if not count:
            return
        session = self.session()
        from tokenizers.decoders import DecodeStream
        start = now()
        tokens = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
        width = tokens.shape[-1]
        if width == 0:
            raise ValueError("tokenized prompt is empty")
        session.check_length(width + count - 1)
        eos = self.model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        decoder = DecodeStream(skip_special_tokens=True)
        generated, timestamps = [], []
        try:
            for index in range(count):
                scores = session.forward(tokens)
                tokens = scores[:, -1].argmax(dim=-1, keepdim=True)
                value = tokens.item()
                generated.append(value)
                timestamps.append(now()-start)
                if value in stop:
                    break
                chunk = decoder.step(self.tokenizer.backend_tokenizer, value)
                if chunk:
                    yield chunk
        finally:
            self.last = dict(prompt_tokens=width, generated_ids=generated, token_ready_ns=timestamps,
                             steps=session.trace, kv_allocated_bytes=session.allocated_bytes,
                             ttft_ns=timestamps[0] if timestamps else None)
            session.close()

    def report(self):
        return dict(device=self.device, reason=self.reason, load_ns=getattr(self, "load_ns", None),
                    parameter_bytes=getattr(self, "parameter_bytes", None), last_request=self.last,
                    compile_events=list(self.pool.events) if self.pool else [])

    def close(self):
        if self.pool:
            self.pool.close()
        self.pool = self.model = self.tokenizer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Session:
    def __init__(self, engine, batch):
        from .attention import Geometry, KVCacheManager, Router
        self.engine = engine
        self.model = engine.model
        cfg = self.model.config
        heads = cfg.num_attention_heads
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        # Initial page granularity is a storage heuristic. Graph capacities are in pages.
        bytes_per_token = 2*batch*cfg.num_key_value_heads*dim*self.model.dtype.itemsize
        page = engine.page_tokens or max(1, min(64, (64*1024)//max(1, bytes_per_token)))
        g = Geometry(batch, heads, cfg.num_key_value_heads, dim, cfg.num_hidden_layers,
                     page, self.model.dtype, engine.device)
        self.kv = KVCacheManager(g, engine.kv_budget)
        # Limit unrolled trace size and transient qualification scratch independently.
        trace_limit = min(16, engine.kv_budget.total // (g.page_bytes*2))
        self.router = Router(engine.pool, self.kv, trace_limit)
        self.trace = []
        self.lock = Lock()
        self.failed = False

    def close(self):
        with self.lock:
            self.failed = True
            self.kv.close()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def allocated_bytes(self):
        return len(self.kv.pages[0]) * self.kv.geometry.page_bytes

    def check_length(self, length):
        if length > self.model.config.max_position_embeddings:
            raise ValueError("model context exceeded")
        if length > self.kv.limit * self.kv.geometry.page:
            raise MemoryError("request exceeds KV budget")

    def forward(self, token_ids):
        import torch
        if token_ids.ndim != 2 or token_ids.shape[0] != self.kv.geometry.batch or not token_ids.shape[1]:
            raise ValueError("expected nonempty [batch, incoming] token ids")
        with self.lock, torch.inference_mode():
            if self.failed or self.model is not self.engine.model:
                raise RuntimeError("session is invalid")
            self.check_length(self.kv.used + token_ids.shape[1])
            # A rejected allocation is retryable. Once a layer can write, a
            # failure invalidates this session and its partially written tail.
            start = now()
            self.kv.reserve(token_ids.shape[1])
            try:
                return self._step(token_ids.to(self.engine.device), start)
            except BaseException:
                self.failed = True
                raise

    def _step(self, tokens, start):
        import torch
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        batch, width = tokens.shape
        used = self.kv.used
        allocated = now()
        plan = self.router.select(width)
        selected = now()
        positions = torch.arange(used, used+width, device=tokens.device)
        backbone = self.model.model
        h = backbone.embed_tokens(tokens)
        cos, sin = backbone.rotary_emb(h, positions.unsqueeze(0))
        for index, layer in enumerate(backbone.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm(h)
            q, k, v = (proj(normed).view(batch, width, -1, attn.head_dim).transpose(1, 2)
                       for proj in (attn.q_proj, attn.k_proj, attn.v_proj))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.kv.write(index, k, v)
            context = self.router.attend(q, positions, index, plan)
            h = h + attn.o_proj(context.transpose(1, 2).reshape(batch, width, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(backbone.norm(h[:, -1:]))
        if tokens.device.type == "mps":
            torch.mps.synchronize()
        self.kv.used += width
        duration = now() - start
        capacity = plan[0]*self.kv.geometry.page if plan else None
        previous = self.trace[-1]["graph_capacity"] if self.trace else None
        self.trace.append(dict(start_ns=start, incoming=width, past=used, visible=self.kv.used, kv_capacity=self.kv.capacity,
                               graph_capacity=capacity, switched=bool(self.trace and previous != capacity),
                               reserve_ns=allocated-start, select_ns=selected-allocated, duration_ns=duration))
        if width == 1 and used:
            old = self.router.step_ns
            self.router.step_ns = duration if not old else (3*old+duration)/4
        return logits
