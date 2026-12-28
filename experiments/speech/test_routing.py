"""Host-side invariants. Test fixtures never enter a study or a plan."""

import contextlib
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from host import ResourceLimit, load, store, system_reserve
from routing_calibration import refilter, trials, verify_outputs
from routing_host import Interference, attempt, check_background
from routing_native import BASELINE, TILES, UNITS, validate
from routing_placement import contract, transitions
from routing_report import (
    check_schedule,
    energy_factors,
    enrollment_cost,
    feedback_trace,
    gains,
    score,
    training_room,
)
from routing_sensitivity import compare as compare_training
from routing_study import ARMS, GOALS, LEGACY, ROUNDS, check_panel, design


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_system_reserve_defaults_to_the_stricter_limit(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(system_reserve(self.root), 15)
        with patch.dict("os.environ", {"ADAPTIVE_BENCH_EXTERNAL_CACHE": "1"}, clear=True):
            self.assertEqual(system_reserve(self.root), 15)
        with patch.dict("os.environ", {"ADAPTIVE_BENCH_EXTERNAL_CACHE": "1"}):
            self.assertEqual(system_reserve("/"), 15)

    def test_calibration_cost_is_weighted_by_actual_counts(self):
        rows = [
            {"ms": 1000, "mj": 2000, "requestCount": 1, "samples": 10},
            {"ms": 2000, "mj": 5000, "requestCount": 4, "samples": 20},
        ]
        self.assertEqual(
            enrollment_cost(rows),
            {"windows": 2, "requests": 5, "samples": 30, "seconds": 9, "joules": 22},
        )

    def test_latency_evidence_respects_class_route_and_window(self):
        def slow(shape=1, route="r"):
            return {
                "decision": {"objective": "performance", "estimatedMS": 100},
                "route": route,
                "request": {"shape": [shape]},
                "feedbackMS": 113,
            }

        w = {"warmResults": [slow(), slow(2)], "results": [slow(), slow(2), slow()]}
        self.assertEqual(
            feedback_trace(w),
            {"latencyObservations": 5, "aboveMargin": 5, "longestStreak": 3, "afterStreak": 0},
        )
        w["results"] += [slow(1, "alternative"), slow()]
        self.assertEqual(feedback_trace(w)["afterStreak"], 1)
        self.assertEqual(feedback_trace({"warmResults": [], "results": [slow()]})["afterStreak"], 0)

    def test_energy_accounting(self):
        def row(ms, chip):
            return {"round": 1, "requests": 4, "chip": chip, "ms": ms, "mj": ms * chip}

        # The faster path consumes more energy because chip power rises.
        a, b = [row(100, 8)], [row(90, 10)]
        self.assertEqual(energy_factors(a, b), {"durationMJ": 90, "powerMJ": -190, "savedMJ": -100})
        self.assertEqual(energy_factors(a + b, b + a)["savedMJ"], 0)
        with self.assertRaises(ValueError):
            energy_factors(a, [{**b[0], "requests": 5}])
        with self.assertRaises(ValueError):
            energy_factors(a, [{**b[0], "mj": 0}])

    def test_second_calibration_is_independent(self):
        training = {
            "rounds": 3,
            "failures": {},
            "baseline": BASELINE,
            "observations": [
                {
                    "request": {"shape": [1]},
                    "route": name,
                    "round": i,
                    "correct": True,
                    "ms": cost,
                    "mj": cost * 10,
                    "samples": 50,
                }
                for name, cost in [(BASELINE, 100), (LEGACY, 96)]
                for i in range(3)
            ],
        }
        original = (training, [{"start": 10, "end": 20}], {(1, "energy"): (BASELINE, "original")})
        second = (training, [{"start": 21, "end": 30}], {(1, "energy"): (LEGACY, "new")})
        self.assertAlmostEqual(compare_training(original, second)[0]["differencePercent"], 4)
        with self.assertRaises(ValueError):
            compare_training(original, original)
        with self.assertRaises(ValueError):
            compare_training(original, ({**training, "identity": "different"}, *second[1:]))

    def test_recalibration_cannot_leak_into_evaluation(self):
        windows = [{"start": 10, "end": 11}, {"start": 13, "end": 14}]
        first = {"study": "first", "start": 2}
        repeat = {"study": "repeat", "start": 15}
        check_schedule(windows, [first, repeat])
        with self.assertRaises(ValueError):
            check_schedule(windows, [first])
        with self.assertRaises(ValueError):
            check_schedule(windows, [{**repeat, "start": 12}])
        with self.assertRaises(ValueError):
            check_schedule(windows[::-1], [repeat])

    def test_adjacent_preference_counts_do_not_relabel_feedback_switches(self):
        def row(name, duration, **decision):
            return {"route": name, "encoderMS": duration, "decision": decision}

        window = {
            "warmResults": [row("gpu/ane/greedy", 1), row(BASELINE, 2000)],
            "results": [
                row("gpu/ane/overlap", 1001),
                row("gpu/ane/greedy", 1042, switched=True),
                row("gpu/ane/padded", 3, reason="retained placement across request classes"),
                row(BASELINE, 1000),
            ],
        }
        self.assertEqual(
            transitions(window),
            {
                "requests": 4,
                "changes": 2,
                "unchanged": 2,
                "longAfter": 1,
                "longSame": 1,
                "retained": 1,
                "withinClass": 1,
                "maxEncoderMS": 1042,
            },
        )

    def test_transfer_requires_a_new_worker_and_frozen_costs(self):
        from unittest.mock import patch

        table = {"observations": []}
        store(self.root / "plan.json", {"table": table})
        store(self.root / "sources.json", {"binary": "a" * 64, "pin": "model"})
        store(self.root / "selection.json", {})
        store(self.root / "observations.json", table)
        with patch("routing_placement.combine", return_value=table):
            with self.assertRaisesRegex(ValueError, "distinct release"):
                contract(self.root, {}, [], "a" * 64)
            with self.assertRaisesRegex(ValueError, "original panels"):
                contract(self.root, {}, [], "b" * 64)
            store(self.root / "observations.json", {"observations": [1]})
            with self.assertRaisesRegex(ValueError, "calibration changed"):
                contract(self.root, {}, [], "b" * 64)

    def test_paired_stability(self):
        self.assertEqual(gains([100, 50], [105, 45]), [-5, 10])
        self.assertTrue(score([4] * 10 + [-1] * 2, 1, 200)["passes"])
        self.assertFalse(score([4] * 9 + [-1] * 3, 1, 200)["passes"])
        self.assertFalse(score([4] * 12, 4, 200)["passes"])
        self.assertFalse(score([4] * 12, 1, 0)["passes"])
        self.assertFalse(score([3] * 12, 1, 200)["passes"])
        with self.assertRaises(ValueError):
            score([5] * 11, 1, 200)

    def test_fixed_selection_and_positions(self):
        rows = []
        for name in (BASELINE, LEGACY):
            for size in (1, 2):
                for i in range(3):
                    cost = {1: 5, 2: 9}[size] if name == LEGACY else 7
                    rows.append(
                        {
                            "correct": True,
                            "request": {"shape": [size]},
                            "ms": cost,
                            "mj": 14 - cost,
                            "samples": 10,
                            "route": name,
                            "round": i,
                        }
                    )
        path = self.root / "plan"
        store(
            path,
            {
                "table": {
                    "observations": rows,
                    "baseline": BASELINE,
                    "rounds": 3,
                    "failures": {},
                }
            },
        )
        info = design(
            path,
            {"audio": list("abcd"), "classes": [2, 1, 1, 1], "inputDigest": "work"},
        )
        self.assertEqual(info["bestFixed"], {"performance": LEGACY, "energy": BASELINE})
        space = training_room(load(path)["table"], [2, 1, 1, 1], info)
        self.assertEqual(space["performance"]["lowest"], 5.5)
        self.assertEqual(space["energy"]["lowest"], 6.5)
        self.assertEqual(space["performance"]["comparisons"]["challenger"]["cost"], 6)
        self.assertAlmostEqual(space["energy"]["comparisons"]["challenger"]["percent"], 50 / 7)
        for goal in GOALS:
            groups = [part for part in info["calls"] if part[0]["goal"] == goal]
            self.assertEqual(len(groups), ROUNDS)
            for i in range(len(ARMS)):
                self.assertEqual(Counter(g[i]["arm"] for g in groups), {k: 2 for k in ARMS})
            for group in groups:
                self.assertTrue(all(t["clips"] == group[0]["clips"] for t in group))
        with self.assertRaises(ValueError):
            check_panel(
                {
                    "audio": ["a", "a"],
                    "readers": ["p", "q"],
                    "seconds": [1, 1],
                    "classes": [1, 1],
                }
            )

    def test_calibration_rotation(self):
        rejected = {"ane/ane/" + k: "failed" for k in TILES}
        info = {"1": {"rejected": rejected, "examples": 2}}
        starts = {}
        for _, _, spec in trials(info):
            starts.setdefault(spec["round"], spec["route"])
            self.assertNotIn(spec["route"], rejected)
        self.assertEqual(len(set(starts.values())), 3)

    def test_embedding_gate_and_stop_token(self):
        samples = [
            {
                "windows": 1,
                "collection": "1",
                "clip": i,
                "errors": {k: 0 for k in UNITS},
            }
            for i in range(2)
        ]
        samples[1]["errors"]["ane"] = 0.005
        rows = [
            {
                "clip": i,
                "encoder": u,
                "decoder": "ane",
                "prefill": t,
                "tokens": 4,
                "ids": "1" * 64,
                "sequenceDigest": "2" * 64,
            }
            for i in range(2)
            for u in UNITS
            if u != "ane"
            for t in TILES
        ]
        rows[-1]["sequenceDigest"] = "3" * 64
        gate = validate(samples, rows, 2)
        self.assertNotIn("ane", gate["units"])
        self.assertIn("cpu/ane/overlap", gate["rejected"])
        self.assertNotIn(BASELINE, gate["rejected"])
        for name, value in [
            ("vectors", samples),
            (
                "inputs",
                [{"collection": "1", "clip": i, "sha256": str(i)} for i in range(2)],
            ),
            ("gate-1", gate),
            ("probes-1", rows),
        ]:
            store(self.root / f"{name}.json", value)
        split = {"sets": [{"length": 1, "examples": [0], "qualification": [1]}]}
        self.assertEqual(refilter(self.root, split)["1"]["examples"], 1)
        samples[1]["windows"] = 2
        store(self.root / "vectors.json", samples)
        with self.assertRaises(ValueError):
            refilter(self.root, split)

    def test_warm_and_steady_must_agree(self):
        item = {
            "clip": 0,
            "tokens": 3,
            "ids": "1" * 64,
            "sequenceDigest": "2" * 64,
            "featureMS": 1,
            "encoderMS": 4,
            "prefillMS": 2,
            "overlapMS": 2,
            "decodeMS": 2,
            "elapsedMS": 10,
        }
        state = {"pressure": 1, "lowPower": False, "thermal": 0, "powerSource": "AC"}
        w = {
            "trial": {"clips": [0]},
            "warmup": 1,
            "warmResults": [item],
            "results": [item],
            "before": state,
            "after": state,
        }
        verify_outputs(w, [item])
        for series in ("warmResults", "results"):
            for key, invalid in [
                ("tokens", 2),
                ("sequenceDigest", "0" * 64),
                ("overlapMS", 5),
                ("prefillMS", 5),
                ("encoderMS", float("nan")),
            ]:
                with self.assertRaises(ValueError):
                    verify_outputs({**w, series: [{**item, key: invalid}]}, [item])

    def test_retry_only_interrupted_resources(self):
        def suspend(root):
            root.mkdir()
            if "finished" in root.name:
                store(root / "evaluation.json", {})
            if root.name.endswith("-01"):
                raise ResourceLimit("free space limit")

        with contextlib.redirect_stdout(io.StringIO()):
            path, _ = attempt(self.root, "paused", suspend, lambda _: {})
            self.assertEqual(path.name, "paused-02")
            self.assertEqual(
                load(self.root / "paused-01/discarded.json")["reason"],
                "ResourceLimit (free space limit)",
            )
            with self.assertRaises(ResourceLimit):
                attempt(self.root, "finished", suspend, lambda _: {})
            self.assertTrue((self.root / "finished-01/invalid.json").exists())
            with self.assertRaises(RuntimeError):
                attempt(self.root, "failure", Path.mkdir, lambda _: self._bad_exit())
            self.assertTrue((self.root / "failure-01/invalid.json").exists())

    @staticmethod
    def _bad_exit():
        raise RuntimeError("unhandled failure mentioning swap limit")

    def test_validation_failure_cannot_be_retried(self):
        def bad(_):
            raise ValueError("different decoded token")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                attempt(self.root, "blocked", Path.mkdir, bad)
            with self.assertRaises(ValueError):
                attempt(self.root, "blocked", Path.mkdir, lambda _: {})
        self.assertTrue((self.root / "blocked-01/invalid.json").is_file())
        self.assertFalse((self.root / "blocked-02").exists())

    def test_resume_rechecks_evidence(self):
        def run(folder):
            folder.mkdir()
            if folder.name.endswith("-01"):
                raise Interference("other compute job")
            store(folder / "raw.json", {"result": 1})

        def audit(folder):
            return load(folder / "raw.json")

        with contextlib.redirect_stdout(io.StringIO()):
            accepted = attempt(self.root, "test", run, audit)
            self.assertEqual(accepted, attempt(self.root, "test", run, audit))
            store(accepted[0] / "raw.json", {"result": 2})
            with self.assertRaises(ValueError):
                attempt(self.root, "test", run, audit)
        self.assertTrue((self.root / "test-01/discarded.json").is_file())
        for field in ({"pressure": 2}, {"busy": 1}, {"cpu": 36}):
            with self.assertRaises(Interference):
                check_background([{"pressure": 1, "busy": 0, "cpu": 14, **field}])


if __name__ == "__main__":
    unittest.main()
