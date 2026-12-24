"""Experimental, explicit-state Qwen2 attention. Graphs never capture request tensors."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import weakref
from threading import Lock
from time import perf_counter_ns as now

import torch


@dataclass(frozen=True)
class Geometry:
    batch: int
    heads: int
    kv_heads: int
    dim: int
    layers: int
    page: int
    dtype: torch.dtype
    device: str

    def __post_init__(self):
        if min(self.batch, self.heads, self.kv_heads, self.dim, self.layers, self.page) < 1:
            raise ValueError("positive dimensions required")
        if self.heads % self.kv_heads:
            raise ValueError("invalid GQA head ratio")

    @property
    def shape(self):
        return (2, self.batch, self.kv_heads, self.page, self.dim)

    @property
    def page_bytes(self):
        return self.layers * math.prod(self.shape) * self.dtype.itemsize

    def empty_page(self):
        return torch.zeros(self.shape, device=self.device, dtype=self.dtype)


class PageBudget:
    """Share a byte ceiling across all active sessions of an engine."""
    def __init__(self, total):
        self.total = self.available = total
        self.lock = Lock()

    def claim(self, size):
        with self.lock:
            if size > self.available:
                raise MemoryError("insufficient free KV pages across sessions")
            self.available -= size

    def release(self, size):
        with self.lock:
            self.available += size


class KVCacheManager:
    """A session commits one full set of layer writes at a token boundary."""
    def __init__(self, geometry, budget):
        self.geometry = geometry
        self.budget = budget
        self.limit = budget.total // geometry.page_bytes
        self._leases = []
        self.pages = [[] for _ in range(geometry.layers)]
        self.used = 0

    @property
    def capacity(self):
        return len(self.pages[0]) * self.geometry.page

    def reserve(self, incoming):
        g = self.geometry
        required = (self.used + incoming + g.page - 1) // g.page
        if incoming <= 0:
            raise ValueError("empty input")
        if required > self.limit:
            raise MemoryError("KV page budget exceeded before append")
        extra = required - len(self.pages[0])
        if extra > 0:
            size = extra * g.page_bytes
            self.budget.claim(size)
            try:
                fresh = [[g.empty_page() for _ in range(extra)] for _ in self.pages]
            except BaseException:
                self.budget.release(size)
                raise
            self._leases.append(weakref.finalize(self, self.budget.release, size))
            for pages, added in zip(self.pages, fresh):
                pages.extend(added)

    def close(self):
        for pages in self.pages:
            pages.clear()
        for release in self._leases:
            release()
        self._leases.clear()
        self.used = 0

    def write(self, layer, k, v):
        size = self.geometry.page
        width = k.shape[-2]
        if self.used + width > self.capacity:
            raise ValueError("unreserved KV write")
        offset = 0
        while offset < width:
            index, start = divmod(self.used + offset, size)
            count = min(width - offset, size - start)
            for target, source in zip(self.pages[layer][index].unbind(0), (k, v)):
                target[:, :, start:start+count].copy_(source[:, :, offset:offset+count])
            offset += count


def online_attention(q, positions, pages, groups, dim, page_size):
    """B,H,Q,D queries. Each page is [2,B,Hkv,P,D]. Global, inclusive causal positions."""
    maximum = torch.full_like(q[..., :1], -torch.inf, dtype=torch.float32)
    total = torch.zeros_like(maximum)
    numerator = torch.zeros_like(q, dtype=torch.float32)
    slots = torch.arange(page_size, device=q.device)
    for i, kv in enumerate(pages):
        k, v = kv.unbind(0)
        scores = q.float() @ k.float().repeat_interleave(groups, dim=1).transpose(-1, -2)
        visible = (slots + i * page_size) <= positions[:, None]
        scores = (scores * (dim ** -0.5)).masked_fill(~visible, -torch.inf)
        # Each query can see key 0. Fully masked later pages therefore contribute zero.
        new_max = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
        scale = (maximum - new_max).exp()
        weights = (scores - new_max).exp()
        numerator = numerator * scale + weights @ v.float().repeat_interleave(groups, dim=1)
        total = total * scale + weights.sum(dim=-1, keepdim=True)
        maximum = new_max
    return (numerator / total).to(q.dtype)


def specialize(geometry, count):
    """Compile and qualify a decode-only graph on isolated scratch tensors."""
    g = geometry
    if g.device != "cpu" or g.dtype != torch.float32:
        raise ValueError("only FP32 CPU specializations qualified")

    def attention(q, positions, pages):
        return online_attention(q, positions, pages, g.heads // g.kv_heads, g.dim, g.page)

    with torch.inference_mode():
        gen = torch.Generator().manual_seed(count)
        query = torch.randn((g.batch, g.heads, 1, g.dim), generator=gen)
        pages = tuple(torch.randn(g.shape, generator=gen) for _ in range(count))
        compiled = torch.jit.trace(attention, (query, torch.tensor([0]), pages), check_trace=False)
        k, v = torch.cat(pages, dim=-2).unbind(0)
        for pos in {0, (count-1)*g.page, count*g.page-1}:
            result = compiled(query, torch.tensor([pos]), pages)
            keys, values = (t[:, :, :pos+1].repeat_interleave(g.heads//g.kv_heads, dim=1) for t in (k, v))
            ref = torch.nn.functional.scaled_dot_product_attention(query, keys, values)
            torch.testing.assert_close(result, ref, rtol=2e-5, atol=2e-5)
    return compiled


class GraphPool:
    """Single producer per key, bounded queue and resident set. Failed graphs stay excluded."""
    def __init__(self, compiler=specialize, limit=4):
        if limit < 1:
            raise ValueError("positive graph limit required")
        self.compiler = compiler
        self.limit = limit
        self.jobs = OrderedDict()
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dj-compile")
        self.events = []
        self.compile_ns = {}

    def _build(self, geometry, count):
        start = now()
        event = dict(start_ns=start, capacity=count*geometry.page, batch=geometry.batch)
        try:
            result = self.compiler(geometry, count)
            event["qualified"] = True
            return result
        except Exception as exc:
            event.update(qualified=False, error=str(exc))
            return None
        finally:
            elapsed = now() - start
            with self.lock:
                event["duration_ns"] = elapsed
                self.events.append(event)
                if event["qualified"]:
                    self.compile_ns[geometry] = elapsed

    def request(self, geometry, count):
        key = geometry, count
        with self.lock:
            if key in self.jobs:
                self.jobs.move_to_end(key)
                return self.jobs[key]
            if len(self.jobs) >= self.limit:
                victim = next((k for k, job in self.jobs.items() if job.done()), None)
                if victim is None:
                    return None
                del self.jobs[victim]
            job = self.worker.submit(self._build, geometry, count)
            self.jobs[key] = job
            return job

    def ready(self, geometry, count):
        with self.lock:
            for g, n in sorted(self.jobs, key=lambda k: k[1]):
                job = self.jobs[g, n]
                if g == geometry and n >= count and job.done() and job.result() is not None:
                    self.jobs.move_to_end((g, n))
                    return n, job.result()
        return None

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.jobs.clear()


class Router:
    """Use measured compile lead and decode cadence to prefetch a feasible next capacity."""
    def __init__(self, pool, kv, max_pages):
        self.pool = pool
        self.kv = kv
        self.limit = min(max_pages, kv.limit)
        self.step_ns = None
        self.target = self.prefetched = 0

    def select(self, incoming):
        g = self.kv.geometry
        need = self.kv.used + incoming
        count = (need + g.page - 1) // g.page
        if not self.pool or count > self.limit:
            return None
        with self.pool.lock:
            build_ns = self.pool.compile_ns.get(g)
        lead = math.ceil(build_ns / self.step_ns) if build_ns and self.step_ns else 0
        # Pin the selected handle for this entire token before an LRU insertion.
        ready = self.pool.ready(g, count)
        if count > self.target:
            if ready:
                self.target = ready[0]
            elif self.prefetched >= count:
                self.target = self.prefetched
            else:
                self.target = min(self.limit, max(count, self.target * 2))
            self.prefetched = 0
        if not ready:
            self.pool.request(g, self.target)
        if self.target < self.limit and need + lead >= self.target * g.page:
            # One prediction per boundary. Recomputing a different key every step
            # can evict an already-qualified successor under noisy decode times.
            successor = self.pool.ready(g, self.target + 1)
            if successor:
                self.prefetched = successor[0]
            elif not self.prefetched:
                self.prefetched = min(self.limit, max(2*self.target, math.ceil((need+lead)/g.page)))
            if not successor and self.pool.limit > 1:
                self.pool.request(g, self.prefetched)
        if incoming != 1:
            return None
        return ready

    def attend(self, q, positions, layer, plan):
        g = self.kv.geometry
        pages = tuple(self.kv.pages[layer])
        if plan:
            count, graph = plan
            if count < len(pages):
                raise ValueError("insufficient graph capacity")
            # Extra graph slots are completely masked. Rebind the first resident
            # page read-only rather than allocating or copying padding pages.
            return graph(q, positions, pages + (pages[0],) * (count-len(pages)))
        return online_attention(q, positions, pages, g.heads // g.kv_heads, g.dim, g.page)
