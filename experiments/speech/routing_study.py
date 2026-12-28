"""Five-way speech study with one additional, preselected best-fixed control."""

import argparse
import math
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from host import Meter, load, measured, meter, run_guarded, store
from librispeech import fingerprint
from routing_calibration import combine, verify_outputs
from routing_host import attempt, child_env, digest, measurement, require, verify_host

ARMS = ("reference", "manual", "fixed", "frozen", "dynamic", "challenger")
GOALS = ("performance", "energy")
LEGACY = "system/ane/padded"
ORDER = (0, 1, 5, 2, 4, 3)
RULES = load(Path(__file__).with_name("routing_protocol.json"))
ROUNDS = RULES["pairedRounds"]
require(ROUNDS == 2 * len(ARMS), "unbalanced permutation count")


def qualified(table, size):
    rejected = {x["route"] for x in table.get("rejections", []) if x["request"]["shape"] == [size]}
    denied = rejected.union(table["failures"])
    samples = [x for x in table["observations"] if x["request"]["shape"] == [size]]
    names = {x["route"] for x in samples if x["correct"] and x["route"] not in denied}
    result = {}
    for name in sorted(names):
        rows = sorted((x for x in samples if x["route"] == name), key=lambda x: x["round"])
        require(
            [x["round"] for x in rows] == list(range(table["rounds"]))
            and all(x["samples"] >= 10 and x["correct"] for x in rows),
            "uncertified candidate",
        )
        result[name] = rows
    return result


def design(plan_file, panel):
    plan = load(plan_file)["table"]
    distribution = Counter(panel["classes"])
    groups = {size: qualified(plan, size) for size in distribution}
    candidates = sorted(set.intersection(*(set(g) for g in groups.values())))
    require(LEGACY in candidates and plan["baseline"] in candidates, "missing original baseline")
    champion = {}
    prices = {}
    for goal, field in zip(GOALS, ["ms", "mj"]):
        prices[goal] = {
            name: statistics.fmean(
                statistics.median(x[field] for x in groups[k][name]) for k in panel["classes"]
            )
            for name in candidates
        }
        champion[goal] = min(candidates, key=prices[goal].get)

    # A balanced Latin square and its reverse. Every route occupies each
    # position twice. Each carries the same warmup schedule and input order.
    calls = []
    for r in range(ROUNDS):
        sequence = sorted(
            range(len(panel["audio"])),
            key=lambda i: fingerprint(f"adaptive-study-v3/{r}/" + panel["audio"][i]),
        )
        order = ORDER if r < len(ARMS) else reversed(ORDER)
        arms = [ARMS[(i + r) % len(ARMS)] for i in order]
        for goal in GOALS if r % 2 == 0 else GOALS[::-1]:
            routes = {
                "reference": plan["baseline"],
                "manual": LEGACY,
                "fixed": LEGACY,
                "challenger": champion[goal],
            }
            calls.append(
                [
                    {
                        "arm": arm,
                        "route": routes.get(arm),
                        "goal": goal,
                        "round": r,
                        "clips": sequence,
                        "cycles": 1,
                    }
                    for arm in arms
                ]
            )
    return {
        "calls": calls,
        "arms": list(ARMS),
        "eligibleFixed": prices,
        "bestFixed": champion,
        "baseline": plan["baseline"],
        "inputDigest": panel["inputDigest"],
        "plan": digest(plan_file),
        "minimumWarmups": RULES["warmups"],
        "minimumWarmMS": RULES["warmMS"],
        "rules": RULES,
    }


def check_panel(panel):
    n = len(panel["classes"])
    require(
        n
        == len(panel["audio"])
        == len(panel["readers"])
        == len(set(panel["audio"]))
        == len(set(panel["readers"]))
        == len(panel["seconds"])
        and n > 0,
        "duplicate audio or reader",
    )
    require(
        not set(panel["readers"]).intersection(panel["trainingReaders"])
        and not set(panel["audio"]).intersection(panel["excludedAudio"]),
        "overlap with earlier recordings",
    )
    require(fingerprint("".join(panel["audio"])) == panel["inputDigest"], "unexpected input digest")
    require(
        [max(1, (round(v * 16000) // 160 + 799) // 800) for v in panel["seconds"]] == panel["classes"],
        "inconsistent shape",
    )


def approve(args):
    folder, training = args.output, args.training
    panel = load(args.panel)
    check_panel(panel)
    plan = training / "plan.json"
    frozen = combine(training, load(training / "sources.json"), load(training / "selection.json"), args.pin)
    require(frozen == load(plan)["table"], "plan differs from measured costs")
    code = digest(args.binary)
    require(code == load(training / "sources.json")["binary"], "different worker used for training")
    registration = design(plan, panel)
    registration["binary"] = code
    folder.mkdir(exist_ok=True, parents=True)
    spec = folder / "design.json"
    if spec.exists():
        require(
            load(spec) == registration
            and load(folder / "panel.json") == panel
            and digest(folder / "plan.json") == digest(plan),
            "registered inputs changed",
        )
    else:
        store(folder / "panel.json", panel)
        (folder / "plan.json").write_bytes(plan.read_bytes())
        store(spec, registration)
    clips = load(args.audio / "manifest.json")
    require([clips[name]["sha256"] for name in sorted(clips)] == panel["audio"], "changed audio manifest")
    return registration, panel


def command(args, mode, result, units):
    return [
        args.binary,
        mode,
        args.model,
        args.pin,
        args.audio,
        args.audio / "manifest.json",
        result,
        "ane",
        units,
    ]


def reference(args, panel):
    def run(root):
        with measurement(root):
            run_guarded(
                root,
                "reference",
                command(args, "truth", root / "reference.json", "system"),
                seconds=800,
                max_rss=3600,
                max_swap=1200,
                env=child_env(root),
            )

    def verify(root):
        verify_host(root, "reference")
        result = load(root / "reference.json")
        require(result["model"] == args.pin, "different reference asset")
        rows = result["rows"]
        require(
            [r["clip"] for r in rows] == list(range(len(panel["audio"])))
            and all(
                r["encoder"] == "system"
                and r["decoder"] == "ane"
                and r["prefill"] == "greedy"
                and len(r["sequenceDigest"]) == len(r["ids"]) == 64
                and r["words"] > 0
                and r["tokens"] > 0
                and math.isclose(r["seconds"], panel["seconds"][r["clip"]])
                for r in rows
            ),
            "incomplete reference",
        )
        return {
            "sha256": digest(root / "reference.json"),
            "clips": len(rows),
            "edits": sum(r["errors"] for r in rows),
            "words": sum(r["words"] for r in rows),
        }

    root, summary = attempt(args.output, "truth", run, verify, args.attempts)
    store(args.output / "reference-index.json", dict(folder=root.name, **summary))
    return load(root / "reference.json")["rows"]


def trial_key(trials):
    trial = trials[0]
    return f"{trial['goal']}-{trial['round']:02}"


def audit_batch(root, batch, trials, truths, registered, plan, classes):
    require(
        batch["identity"] == plan["identity"] and batch["planDigest"] == registered["plan"],
        "model or plan changed",
    )
    for window in batch["windows"]:
        verify_outputs(window, truths)
    verify_host(root, "evaluation")
    power = Meter(root / "power.jsonl")
    allowed = {k: qualified(plan, k) for k in set(classes)}
    require(
        [w["trial"] for w in batch["windows"]]
        == [{k: v for k, v in t.items() if v is not None} for t in trials],
        "order changed",
    )
    records = []
    last = 0
    for w in batch["windows"]:
        trial = w["trial"]
        require(w["start"] > last and w["end"] > w["start"], "overlap")
        last = w["end"]
        metric = measured(w, power)
        for r in w["warmResults"] + w["results"]:
            require(r["route"] in allowed[classes[r["clip"]]], "unqualified execution")
            if trial["arm"] in ("frozen", "dynamic"):
                d = r["decision"]
                require(
                    d["route"] == r["route"]
                    and d["objective"] == d["requested"] == trial["goal"]
                    and d["calibrated"]
                    and r["request"]["shape"] == [classes[r["clip"]]],
                    "unverified automatic decision",
                )
            else:
                require(r["route"] == trial["route"], "route not pinned")
                if trial["arm"] == "fixed":
                    require(not r["decision"]["calibrated"], "forced route claimed calibration")
        records.append(dict(arm=trial["arm"], round=trial["round"], goal=trial["goal"], **metric))
    return records


def collect(args, registered, panel, truths):
    output = args.output
    require(digest(args.binary) == registered["binary"], "worker changed")
    plan = load(output / "plan.json")["table"]
    units = sorted({row["route"].split("/")[0] for row in plan["observations"]})
    # One fresh process per arm limits the effect of a background load spike.
    # Retry only an interrupted window, in place, before advancing the order.
    for trial in (item for group in registered["calls"] for item in group):
        jobs = [trial]
        key = trial_key(jobs) + "-" + trial["arm"]
        if args.until is not None and jobs[0]["round"] >= args.until:
            break

        def run(root, key=key, jobs=jobs, trial=trial):
            with measurement(root):
                print("Measuring", key, flush=True)
                with tempfile.TemporaryDirectory(dir=args.private) as tmp:
                    file = Path(tmp) / "schedule.json"
                    store(
                        file,
                        {
                            "nativeQualification": True,
                            "includeOverlap": True,
                            "baseline": registered["baseline"],
                            "trials": jobs,
                            "plan": str((output / "plan.json").absolute()),
                            "minimumWarmups": registered["minimumWarmups"],
                            "minimumWarmMS": registered["minimumWarmMS"],
                        },
                    )
                    with meter(root, "power"):
                        run_guarded(
                            root,
                            "evaluation",
                            command(args, "batch", root / "evaluation.json", ",".join(units)) + [file],
                            seconds=2400,
                            max_rss=3600,
                            max_swap=1200,
                            env=child_env(root),
                        )
                if trial["arm"] in ("frozen", "dynamic"):
                    log = subprocess.check_output(
                        [args.binary, "decisions", root / "evaluation.json", output / "plan.json"],
                        env=child_env(root),
                        text=True,
                        timeout=120,
                    )
                    (root / "decisions.log").write_text(log)

        def verify(root, jobs=jobs, trial=trial):
            batch = load(root / "evaluation.json")
            records = audit_batch(root, batch, jobs, truths, registered, plan, panel["classes"])
            replay = None
            if trial["arm"] in ("frozen", "dynamic"):
                replay = (root / "decisions.log").read_text()
                require("Verified" in replay, "missing Swift replay")
            return {
                "observed": records,
                "batch": digest(root / "evaluation.json"),
                "power": digest(root / "power.jsonl"),
                "replay": replay,
            }

        attempt(output, key, run, verify, args.attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "panel", "audio", "model", "binary", "output", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--until", type=int)
    parser.add_argument("--attempts", type=int, default=5)
    options = parser.parse_args()
    protocol, inputs = approve(options)
    reference_rows = reference(options, inputs)
    collect(options, protocol, inputs, reference_rows)
