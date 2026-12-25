import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_inference import HardwareProfiler
from adaptive_inference import hardware as hw
from experiments.layers import fit


class ProfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.profiler = HardwareProfiler(self.root)
        self.identity = {"sdk": "A", "metal": {"family": "test"}, "driver": "D"}
        self.live = {"pressure": "unknown"}
        self.profiler.registry.probe = lambda root: (dict(self.identity), dict(self.live))
        lock = patch.object(hw, "LOCK", self.root / "lock")
        lock.start()
        self.addCleanup(lock.stop)

    def test_invalidation_and_fresh_resources(self):
        p = self.profiler
        self.assertEqual(p.profile()["cache"], "fresh")
        self.live["pressure"] = "warning"
        cached = p.profile()
        self.assertEqual(cached["cache"], "disk")
        self.assertEqual(cached["live"], self.live)
        for key in ("sdk", "driver", "metal", "build", "frameworks", "clang", "probes"):
            self.identity[key] = "changed"
            self.assertEqual(p.profile()["cache"], "fresh")
        self.assertEqual(p.profile(refresh=True)["cache"], "fresh")

    def test_only_metal_capabilities_reach_the_profile_and_cache(self):
        metal = {"name": "test", "available": True, "private_tag": "sensitive-a"}
        self.identity["metal"] = metal
        cache = self.root / "profile-0.json"
        # A previous profiler may have persisted the native inventory without filtering it.
        old = dict(identity=self.identity, rounds=0, measurements={})
        hw.publish(cache, dict(body=old, checksum=hw.digest(old)))
        fresh = self.profiler.profile()
        self.assertEqual(fresh["cache"], "fresh")
        self.assertEqual(fresh["identity"]["metal"], {"name": "test", "available": True})
        self.assertNotIn("sensitive-a", cache.read_text())
        self.assertEqual(fresh["fingerprint"], hw.digest(fresh["identity"]))
        self.assertEqual(metal["private_tag"], "sensitive-a")
        metal["private_tag"] = "sensitive-b"
        warm = self.profiler.profile()
        self.assertEqual(warm["cache"], "disk")
        self.assertEqual(warm["fingerprint"], fresh["fingerprint"])
        self.assertNotIn("private_tag", json.dumps(warm))
        metal["name"] = "other"
        self.assertEqual(self.profiler.profile()["cache"], "fresh")

    def test_published_inventories_use_capability_fingerprints(self):
        evidence = Path(__file__).resolve().parents[1] / "docs" / "evidence"
        for name in ("inventory", "inventory-warm", "profile"):
            with self.subTest(name=name):
                record = json.loads((evidence / (name + ".json")).read_text())
                identity = record["identity"]
                self.assertLessEqual(set(identity["metal"]), hw.METAL_CAPABILITIES)
                self.assertEqual(record["fingerprint"], hw.digest(identity))

    def test_malformed_and_tampered(self):
        p = self.profiler
        p.profile()
        path = self.root / "profile-0.json"
        for text in ("{", "null", "[]", '{"body": 3, "checksum": "bad"}'):
            path.write_text(text)
            self.assertEqual(p.profile()["cache"], "fresh")
        record = json.loads(path.read_text())
        record["body"]["measurements"] = {"untrusted": 1}
        path.write_text(json.dumps(record))
        self.assertEqual(p.profile()["measurements"], {})

    def test_queued_measurement_is_opt_in(self):
        import fcntl

        def measure(*args):
            with hw.LOCK.open("a") as another:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return {}

        p = self.profiler
        with patch.object(p.registry, "benchmark", side_effect=measure) as m:
            p.profile()
            m.assert_not_called()
            for rounds in (3, 3, 5):
                p.profile(benchmark=True, rounds=rounds)
            self.assertEqual(m.call_count, 2)
            self.assertEqual(p.profile()["measurements"], {})

    def test_errors_are_diagnostic_and_retryable(self):
        p = self.profiler
        with patch.object(p.registry, "benchmark", return_value={"cpu": {"error": "failed"}}):
            for _ in range(2):
                self.assertEqual(p.profile(benchmark=True)["cache"], "uncached_failure")
        self.assertFalse(list(self.root.glob("*.json")))
        with self.assertRaises(ValueError):
            p.profile(benchmark=True, rounds=1)

    def test_failed_publication_preserves_previous(self):
        path = self.root / "result"
        hw.publish(path, {"ok": 1})
        with self.assertRaises(ValueError):
            hw.publish(path, {"ok": float("nan")})
        self.assertEqual(json.loads(path.read_text()), {"ok": 1})
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_linear_fit(self):
        rows = [dict(depth=i, fused_ns=[2*i+7], separate_ns=[9*i]) for i in [1, 3, 5]]
        self.assertEqual(fit(rows)["estimated_intercept_ns"], 7)
        self.assertEqual(fit(rows)["median_gap_per_removed_call_ns"], 7)
        self.assertIn("error", fit(rows[:2]))

    def test_summary_separates_first_token_and_decode(self):
        from adaptive_inference.benchmark import summarize
        rows = [dict(step_ns=[1000, 20, 40], elapsed_ns=1060)] * 3
        data = summarize(rows, prompt_tokens=4)
        self.assertEqual(data["inter_token_ns"]["p95"], 40)
        self.assertEqual(data["median_ttft_ns"], 1000)
        self.assertAlmostEqual(data["decode_tokens_per_s"], 1e9/30)
        self.assertIsNone(summarize([dict(step_ns=[1], elapsed_ns=1)], 1)["decode_tokens_per_s"])

    def test_request_trace_preserves_clock_and_filters_earlier_jobs(self):
        from experiments.report import export_request
        record = {"last_request": {"steps": [dict(start_ns=21000, duration_ns=5400, visible=1)]},
                  "compile_events": [dict(start_ns=1, duration_ns=15), dict(start_ns=20000, duration_ns=2000)]}
        export_request(record, self.root)
        events = json.loads((self.root / "trace.json").read_text())["traceEvents"]
        self.assertEqual([(r["ts"], r["dur"]) for r in events], [(21, 5.4), (20, 2)])
        self.assertEqual(len((self.root / "steps.csv").read_text().splitlines()), 2)

    def test_partial_layer_results_are_retained_but_not_qualified(self):
        import asyncio
        from experiments.layers import collect

        async def fail_at_second_depth(setup, rows):
            setup.append(dict(name="layer0"))
            rows.append(dict(depth=1))
            raise ValueError("depth 2 failed")

        result = asyncio.run(collect("ane", fail_at_second_depth))
        self.assertEqual(result["rows"], [{"depth": 1}])
        self.assertEqual(result["setup"], [{"name": "layer0"}])
        self.assertFalse(result["qualified"])
        self.assertIn("depth 2 failed", result["error"])
        self.assertNotIn("fit", result)
