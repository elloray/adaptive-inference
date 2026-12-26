"""Exercise the installed Swift command through a fresh process for each call."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from speech.host import exclusive, load, meter, run_guarded, store


def test(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "USE_OS_COREAI", "USE_LOCAL_COREAI", "VIRTUAL_ENV"):
        env.pop(k, None)
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"

    # Do not let the native executable discover Python from this virtual environment.
    def run(*cmd, success=True):
        result = subprocess.run([args.binary, *cmd], capture_output=True, timeout=600, env=env, check=False)
        if result.returncode < 0 or (result.returncode == 0) != success:
            reason = result.stderr.decode(errors="replace").splitlines()[-1:]
            raise RuntimeError(f"unexpected {cmd[0]} result {result.returncode}: {reason}")
        return result.stdout

    logs = {}

    def call(name, *cmd, silent=False):
        report = out / (name + ".json")
        tail = ["--private"] if silent else []
        if cmd[0] == "transcribe":
            output = run_guarded(
                out,
                name,
                [args.binary, *cmd, "--report", report, *tail],
                600,
                env=env,
                max_rss=3200,
                max_swap=1200,
                capture=True,
            )
        else:
            output = run(*cmd, "--report", report, *tail)
        if silent and output:
            raise ValueError("private output was not suppressed")
        logs[name] = load(report)
        return output

    if args.fixtures:
        fixtures = args.fixtures
        path = fixtures / "classifier.aimodel"
        request = fixtures / "call.json"
        plan = out / "plan.json"
        profile = json.loads(run("profile"))
        info = json.loads(run("inspect", path))
        assert not any(key in str(profile) for key in ["registry_id", "hostname", "machine_id"])
        assert len(info["programs"][0]["entries"]) == 2
        run("inspect", path, "--digest", "0" * 64, success=False)
        run("run", path, request, "--unit", "unknown", success=False)
        same = load(fixtures / "calls.json")[0]["examples"]
        store(out / "overlap.json", [{"examples": same, "qualification": same}])
        run("calibrate", path, out / "overlap.json", "--save", out / "invalid-plan.json", success=False)
        assert not (out / "invalid-plan.json").exists()
        target = [2 * v for v in load(request)["inputs"]["x"]["values"]]

        def check(name, *tail):
            y = json.loads(call(name, "run", path, request, *tail))["twice"]
            assert y["shape"] == [1, 8, 7] and y["dtype"] == "float32"
            assert (
                len(y["values"]) == len(target)
                and max(abs(a - b) for a, b in zip(target, y["values"])) < 1e-5
            )

        home = (out / "graph-plans").resolve()
        if args.install:
            home.mkdir()
            env.update(ADAPTIVE_PLAN_DIRECTORY=str(home))
            check("cold", "--goal", "performance")
            cold = logs["cold"]["decision"]
            assert cold["route"] == "system" and not cold["calibrated"]
            assert not list(home.glob("*.json"))
        check("system", "--unit", "system")
        run("specialize", path, "--unit", "gpu")
        run("prime", path, "--unit", "gpu")
        command = ["calibrate", path, fixtures / "calls.json"]
        if not args.install:
            command.extend(["--save", plan])
        if args.power:
            with meter(out, "calibration"):
                run(*command, "--power-file", out / "calibration.jsonl")
        else:
            run(*command)
        if args.install:
            [installed] = home.glob("*.json")
            plan.write_bytes(installed.read_bytes())
        observations = load(plan)["table"]
        assert all(r["correct"] for r in observations["observations"])
        assert len(observations["observations"]) >= 3
        if args.power:
            assert all(r.get("mj", 0) > 0 and r["samples"] >= 10 for r in observations["observations"])
        store(out / "measurements.json", observations)
        run("plan", out / "measurements.json", "--save", out / "import.json")
        check("performance", "--goal", "performance", "--plan", out / "import.json")
        check("energy", "--goal", "energy", "--plan", plan)
        assert logs["performance"]["decision"]["calibrated"]
        assert logs["energy"]["decision"]["calibrated"] == args.power
        if args.install:
            for goal in ("performance", "energy"):
                name = "installed-" + goal
                check(name, "--goal", goal)
                assert logs[name]["decision"] == logs[goal]["decision"]
            assert installed.read_bytes() == plan.read_bytes()
            # Damage a throwaway copy. An explicit path must surface the error.
            broken = out / "broken-plans"
            broken.mkdir()
            damaged = broken / installed.name
            damaged.write_bytes(b"{}")
            env.update(ADAPTIVE_PLAN_DIRECTORY=str(broken.resolve()))
            check("fallback", "--goal", "performance")
            assert logs["fallback"]["decision"] == cold
            run("run", path, request, "--plan", damaged, success=False)
            env.update(ADAPTIVE_PLAN_DIRECTORY=str(home))
        family = fixtures / "family"
        info = json.loads(run("inspect", family))
        assert info["kind"] == "family" and len(info["programs"]) == 3
        run("run", family, request, "--route", "n12", success=False)
        run("run", family, request, "--route", "n8", "--unit", "ane", success=False)
        run("run", family, request, "--route", "missing", success=False)
        y = json.loads(call("static", "run", family, request, "--route", "n8"))["twice"]
        assert y["shape"] == [1, 8, 7] and max(abs(a - b) for a, b in zip(target, y["values"])) < 1e-5
        if args.family:
            fplan = out / "family-plan.json"
            run("calibrate", family, fixtures / "calls.json", "--digest", info["digest"], "--save", fplan)
            trained = load(fplan)["table"]
            assert set(trained["failures"]) == {"bad-math", "missing"}
            assert {row["route"] for row in trained["observations"]} == {"reference", "n8"}
            y = json.loads(call("family", "run", family, request, "--plan", fplan))["twice"]
            assert max(abs(a - b) for a, b in zip(target, y["values"])) < 1e-5
            assert logs["family"]["decision"]["calibrated"]
        root = args.text or fixtures / "tiny"
        run("inspect", root)
        texts = [
            call(label, "generate", root, "a b c v4", "--route", route, "--max", "4")
            for label, route in [("cpu", "cpu/paged"), ("whole", "cpu/full"), ("mps", "mps/paged")]
        ]
        assert texts[0] == texts[1] == texts[2]
        assert all("tokenDigest" not in logs[tag] for tag in ("cpu", "whole", "mps"))
        run("generate", root, "a b c", "--private", "--token-fingerprint", success=False)
        run("generate", root, "a b c", "--plan", plan, success=False)
        run("generate", root, "a b c", "--max", "0", success=False)
        print(
            "Native CLI graph and language checks passed with",
            len(observations["observations"]),
            "round records",
        )
    if args.speech:
        required = (args.pin, args.wav, args.plan)
        if not all(required):
            raise ValueError("provide --pin, --wav and --plan")
        info = json.loads(run("inspect", args.speech, "--digest", args.pin))
        assert info["kind"] == "speech" and info["digest"] == args.pin
        plan = load(args.plan)["table"]
        decoder = plan["baseline"].split("/")[1]
        common = ("transcribe", args.speech, args.wav, "--digest", args.pin, "--token-fingerprint")
        expected = call("direct", *common, "--mode", "direct", "--decoder", decoder)
        assert expected.strip() and "receipt" not in logs["direct"]
        assert len(logs["direct"]["tokenDigest"]) == 64
        with_stop = plan["identity"]["revision"] == "speech-v3"
        if with_stop:
            assert len(logs["direct"]["sequenceDigest"]) == 64

        def parity(tag):
            assert logs[tag]["tokenDigest"] == logs["direct"]["tokenDigest"]
            if with_stop:
                assert logs[tag]["sequenceDigest"] == logs["direct"]["sequenceDigest"]
        run(*common, "--private", success=False)
        if args.legacy_plan:
            legacy = load(args.legacy_plan)["table"]["identity"]
            assert legacy["revision"] in {"speech-v1", "speech-v2"}
            assert legacy["revision"] != plan["identity"]["revision"]
            assert legacy["model"] == plan["identity"]["model"]
            assert legacy["hardware"] == plan["identity"]["hardware"]
            assert all(route in plan["identity"]["routes"] for route in legacy["routes"])
            run(*common, "--plan", args.legacy_plan, "--decoder", decoder, success=False)
            logs["legacy-plan-rejected"] = {}
        for goal in ("performance", "energy"):
            for mode in ("frozen", "dynamic"):
                tag = goal + "-" + mode
                result = call(
                    tag, *common, "--goal", goal, "--mode", mode, "--plan", args.plan, "--decoder", decoder
                )
                assert result == expected and logs[tag]["tokens"] == logs["direct"]["tokens"]
                parity(tag)
                choice = logs[tag]["receipt"]["decision"]
                assert (
                    choice["requested"] == goal
                    and choice["calibrated"]
                    and choice["route"] not in plan["failures"]
                )
        active = logs["energy-dynamic"]["receipt"]["decision"]["route"].split("/")
        run("transcribe", args.speech, args.wav, "--mode", "dynamic", "--encoder", active[0], success=False)
        fixed = call(
            "speech-fixed",
            *common,
            "--mode",
            "fixed",
            "--encoder",
            active[0],
            "--decoder",
            active[1],
            "--prefill",
            active[2],
        )
        assert fixed == expected
        parity("speech-fixed")
        call(
            "speech-private",
            *common[:-1],
            "--goal",
            "energy",
            "--plan",
            args.plan,
            "--decoder",
            decoder,
            silent=True,
        )
        assert not {"tokenDigest", "sequenceDigest"}.intersection(logs["speech-private"])
        assert logs["speech-private"]["receipt"]["decision"]["route"] == "/".join(active)
        run("inspect", args.speech, "--digest", "0" * 64, success=False)
        if args.install:
            # Exercise the one-model + goal entry in a clean, per-test preferences directory.
            # Do not replace an application user's actual calibration.
            home = (out / "isolated-plans").resolve()
            home.mkdir()
            env.update(ADAPTIVE_PLAN_DIRECTORY=str(home))
            cold = call(
                "cold-speech",
                "transcribe",
                args.speech,
                args.wav,
                "--goal",
                "energy",
                "--token-fingerprint",
            )
            decision = logs["cold-speech"]["receipt"]["decision"]
            assert not decision["calibrated"] and not list(home.glob("*.json"))
            assert decision["route"] == plan["baseline"] and cold == expected
            parity("cold-speech")
            store(out / "observations.json", plan)
            run("plan", out / "observations.json")
            matches = list(home.glob("*.json"))
            assert len(matches) == 1 and load(matches[0])["table"] == plan
            for goal in ("energy", "performance"):
                tag = "automatic-" + goal
                output = call(
                    tag, "transcribe", args.speech, args.wav, "--goal", goal, "--token-fingerprint"
                )
                parity(tag)
                choice = logs[tag]["receipt"]["decision"]
                assert output == expected and choice["calibrated"]
                assert choice["route"] == logs[goal + "-dynamic"]["route"]
        print("Native speech CLI verified direct, fixed, frozen, dynamic and private output")
    store(
        out / "validation.json",
        {"binarySHA256": hashlib.sha256(args.binary.read_bytes()).hexdigest(), "verified": sorted(logs)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--fixtures", type=Path)
    cli.add_argument("--text", type=Path)
    cli.add_argument("--power", action="store_true")
    cli.add_argument("--family", action="store_true")
    cli.add_argument(
        "--install", action="store_true", help="verify automatic plan discovery under isolated preferences"
    )
    cli.add_argument("--speech", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--wav", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--legacy-plan", type=Path, help="verify rejection of an incompatible older plan")
    args = cli.parse_args()
    if not (args.speech or args.fixtures):
        cli.error("specify --fixtures or --speech")
    with exclusive():
        test(args)
