import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from deep_jit.adaptive.engine import Engine
from deep_jit.adaptive.models import inspect_model, inventory

HAS_TORCH = importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")


class ModelTests(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "config.json").write_text(json.dumps(dict(model_type="deepseek_v2", n_routed_experts=64)))
            self.assertFalse(inspect_model(work)["eligible"])
            (folder / "config.json").write_text(json.dumps(dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"])))
            self.assertEqual(inspect_model(work)["missing_shards"], ["model.safetensors"])
            (folder / "model.safetensors.index.json").write_text('{"weight_map":{"a":"../x.safetensors"}}')
            self.assertIn("invalid", inventory([folder])[0]["reason"])
            gguf = folder / "test.gguf"
            gguf.write_bytes(b"GGUF")
            self.assertFalse(inspect_model(gguf)["eligible"])

    def test_no_implicit_device_or_download(self):
        with self.assertRaises(ValueError):
            Engine(devices=["ane"])
        with self.assertRaises(ValueError):
            Engine("missing/repo").load()


@unittest.skipUnless(HAS_TORCH, "optional torch + transformers required")
class DenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch
        from examples.adaptive.validate import checkpoint
        cls.work = tempfile.TemporaryDirectory()
        cls.path = Path(cls.work.name)
        cls.addClassCleanup(cls.work.cleanup)
        checkpoint(cls.path)

    def engine(self, **kwargs):
        engine = Engine(self.path, page_tokens=kwargs.pop("page", 3), memory_budget=2**20, **kwargs)
        self.addCleanup(engine.close)
        return engine

    def compare(self, session, ids, width):
        with torch.inference_mode():
            actual = session.forward(ids[:, -width:])
            expected = session.model(ids, use_cache=True)
            torch.testing.assert_close(actual, expected.logits[:, -1:], atol=2e-6, rtol=2e-5)
            self.assertTrue(torch.equal(actual.argmax(-1), expected.logits[:, -1:].argmax(-1)))
            for layer, pages in zip(expected.past_key_values.layers, session.kv.pages):
                key, value = torch.cat(pages, dim=-2).unbind(0)
                for x, y in ((key, layer.keys), (value, layer.values)):
                    torch.testing.assert_close(x[:, :, :ids.shape[1]], y, atol=2e-6, rtol=2e-5)

    def test_paged_prefix_dialogue_and_isolation(self):
        engine = self.engine()
        for batch in (1, 2):
            a, b = engine.session(batch), engine.session(batch)
            ids = torch.arange(24*batch).view(batch, 24) % 32
            self.compare(a, ids[:, :5], 5)
            ptr = a.kv.pages[0][0].data_ptr()
            self.compare(b, ids[:, 1:6], 5)
            self.assertNotEqual(ptr, b.kv.pages[0][0].data_ptr())
            self.compare(a, ids[:, :6], 1)
            self.compare(a, ids[:, :7], 1)
            self.compare(a, ids, 17)
            self.assertEqual(ptr, a.kv.pages[0][0].data_ptr())
            self.assertEqual(b.kv.used, 5)

    def test_compiled_hot_switch_boundaries(self):
        engine = self.engine(jit=True)
        session = engine.session()
        g = session.kv.geometry
        ids = torch.arange(15).view(1, -1)
        for n in (1, 2, 4):
            graph = engine.pool.request(g, n).result(timeout=15)
            self.assertIsNotNone(graph, engine.pool.events)
        for n in range(1, 14):
            self.compare(session, ids[:, :n], 1)
        self.assertEqual([r["graph_capacity"] for r in session.trace[:12]], [3]*3+[6]*3+[12]*6)
        self.assertGreaterEqual(sum(r["switched"] for r in session.trace), 2)

    def test_failure_fallback_and_oom(self):
        engine = self.engine(jit=True)
        session = engine.session()
        engine.pool.compiler = lambda *args: 1/0
        engine.pool.request(session.kv.geometry, 1).result(timeout=5)
        ids = torch.tensor([[2, 1, 2]])
        self.compare(session, ids, 3)
        self.assertFalse(engine.pool.events[0]["qualified"])
        session.kv.limit = 1
        with self.assertRaises(MemoryError):
            session.forward(ids[:, -1:])
        self.assertEqual(session.kv.used, 3)
        self.assertFalse(session.failed)
        with self.assertRaises(MemoryError):
            Engine(self.path, memory_budget=1).load()

    def test_running_session_picks_up_late_real_graph(self):
        from deep_jit.adaptive.attention import specialize
        engine = self.engine(jit=True)
        session = engine.session()
        g = session.kv.geometry
        gate = threading.Event()
        self.addCleanup(gate.set)

        def delayed(geometry, count):
            if count == 2:
                if not gate.wait(10):
                    raise TimeoutError("test release missing")
            return specialize(geometry, count)

        engine.pool.compiler = delayed
        engine.pool.request(g, 1).result(timeout=10)
        ids = torch.arange(5).reshape(1, -1)
        self.compare(session, ids[:, :2], 2)
        ptr = session.kv.pages[0][0].data_ptr()
        self.compare(session, ids[:, :3], 1)
        self.assertIn((g, 2), engine.pool.jobs)
        # The 3-slot graph cannot run token four. The next graph is still compiling.
        self.compare(session, ids[:, :4], 1)
        gate.set()
        engine.pool.request(g, 2).result(timeout=10)
        self.compare(session, ids, 1)
        self.assertEqual([r["graph_capacity"] for r in session.trace], [None, 3, None, 6])
        self.assertEqual(session.kv.pages[0][0].data_ptr(), ptr)

    def test_late_compile_dedup_and_eviction(self):
        from deep_jit.adaptive.attention import GraphPool
        event = threading.Event()
        pool = GraphPool(lambda *args: event.wait(5), 1)
        self.addCleanup(pool.close)
        self.addCleanup(event.set)
        engine = self.engine()
        session = engine.session()
        session.router.pool = pool
        g = session.kv.geometry
        job = pool.request(g, 1)
        self.assertIs(job, pool.request(g, 1))
        self.assertIsNone(pool.request(g, 2))
        self.compare(session, torch.tensor([[1]]), 1)
        self.assertIsNone(session.trace[0]["graph_capacity"])
        event.set()
        job.result(timeout=5)
        pool.request(g, 2).result(timeout=5)
        self.assertEqual(len(pool.jobs), 1)
        self.assertNotIn((g, 1), pool.jobs)

    def test_stable_softmax_with_extreme_inputs_and_masked_tail(self):
        from deep_jit.adaptive.attention import online_attention
        gen = torch.Generator().manual_seed(5)
        q = torch.randn(2, 4, 5, 8, generator=gen) * 100
        k, v = torch.randn(2, 2, 2, 12, 8, generator=gen)
        k *= 100
        pages = torch.stack((k, v)).split(3, dim=-2)
        positions = torch.arange(5) + 2
        actual = online_attention(q, positions, pages, 2, 8, 3)
        mask = torch.arange(12) <= positions[:, None]
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    def test_sessions_share_a_budget_and_release_pages(self):
        engine = self.engine()
        a = engine.session()
        g = a.kv.geometry
        engine.kv_budget.available = g.page_bytes
        ids = torch.tensor([[2, 1, 2]])
        self.compare(a, ids, 3)
        b = engine.session()
        with self.assertRaises(MemoryError):
            b.forward(ids)
        self.assertFalse(b.failed)
        self.assertEqual(b.allocated_bytes, 0)
        a.close()
        a.close()
        self.assertEqual(engine.kv_budget.available, g.page_bytes)
        self.compare(b, ids, 3)
        b.close()
        self.assertEqual(engine.kv_budget.available, g.page_bytes)

    def test_failed_write_invalidates_single_session(self):
        from unittest.mock import patch
        engine = self.engine()
        a, b = engine.session(), engine.session()
        ids = torch.tensor([[2, 1, 2]])
        with patch.object(a.router, "attend", side_effect=ValueError("injected")):
            with self.assertRaises(ValueError):
                a.forward(ids)
        self.assertEqual(a.kv.used, 0)
        with self.assertRaises(RuntimeError):
            a.forward(ids)
        self.compare(b, ids, 3)

    def test_greedy_reference(self):
        engine = self.engine()
        engine.load()
        with torch.inference_mode():
            tokens = torch.tensor([[1, 2, 3]])
            for _ in range(5):
                scores = engine.model(tokens, use_cache=False, logits_to_keep=1).logits
                tokens = torch.cat((tokens, scores[:, -1].argmax(dim=-1, keepdim=True)), 1)
        engine.generate("a b c", 5, stream=False)
        self.assertEqual(engine.last["generated_ids"], tokens[0, 3:].tolist())

    def test_stream_and_cli(self):
        engine = self.engine()
        stream = "".join(engine.generate("a b c", 5))
        ids = engine.report()["last_request"]["generated_ids"]
        self.assertEqual(engine.tokenizer.decode(ids, skip_special_tokens=True), stream)
        self.assertEqual([step["incoming"] for step in engine.last["steps"]], [3, 1, 1, 1, 1])
        self.assertEqual(stream, engine.generate("a b c", 5, stream=False))
        output = self.path / "cli.json"
        text = subprocess.check_output([sys.executable, "-B", "-m", "deep_jit.adaptive", "generate",
                                        self.path, "a b c", "--max-new-tokens", "5",
                                        "--memory-budget", str(2**20), "--output", output], text=True)
        self.assertEqual(text.rstrip("\n"), stream)
        self.assertEqual(json.loads(output.read_text())["last_request"]["generated_ids"], ids)
