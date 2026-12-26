"""Build a self-contained offline overview from independently audited studies."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from speech.host import load, store


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_windows(directory):
    with (directory / "windows.csv").open() as stream:
        samples = [r for r in csv.DictReader(stream) if r.get("phase", "evaluation") == "evaluation"]
    result = []
    for r in samples:
        result.append(
            dict(
                arm=r["arm"],
                goal=r["goal"],
                round=int(r["round"]),
                **{
                    k: float(r[k])
                    for k in ("ms", "mj", "p95", "chip", "cpu", "ane", "gpu", "samples", "requests")
                },
            )
        )
    require(len({(r["arm"], r["round"], r["goal"]) for r in result}) == len(result), "duplicate cycle")
    return result


def speech(directory):
    d = load(directory / "results.json")
    groups = []
    for row in d["summary"]:
        if row["phase"] != "evaluation":
            continue
        require(not row["mismatch"], "mismatched token sequences")
        keep = (
            "goal",
            "arm",
            "ms",
            "mj",
            "p95",
            "chip",
            "cpu",
            "ane",
            "gpu",
            "gains",
            "routes",
            "calibrated",
            "requests",
            "switched",
        )
        groups.append({k: row[k] for k in keep})
    require(len(groups) == 10, "missing speech comparison")
    return {
        "groups": groups,
        "rounds": paired_windows(directory),
        "fixed": d["fixed"],
        "plan": d["plan"],
        "total": len(d["split"]["seconds"]),
        "heldOut": len(d["split"]["groups"]["evaluation"]),
        "cost": d["calibrationCost"],
        "environment": d["environment"],
        "model": d["identity"]["model"],
        "baseline": d["baseline"],
    }


def speech_replay(directory):
    study = load(directory / "audit.json")
    require(study["mismatches"] == 0 and study["windows"] == len(study["groups"]) * 3, "invalid recheck")
    document = load(directory / "protocol.json")
    require(study["scenario"] == document["scenario"] and study["plan"] == document["plan"], "plan changed")
    windows = load(directory / "evaluation.json")["windows"]
    for group in study["groups"]:
        requests = [
            r
            for w in windows
            if (w["trial"]["arm"], w["trial"]["goal"]) == (group["arm"], group["goal"])
            for r in w["results"]
        ]
        group["routes"] = dict(Counter(r["route"] for r in requests))
        group["calibrated"] = sum(bool(r.get("decision", {}).get("calibrated")) for r in requests)
        group["requests"] = len(requests)
        group["switched"] = sum(bool(r.get("decision", {}).get("switched")) for r in requests)
    return dict(
        **study, fixed=document.get("fixed"), parent=document["parent"], rounds=paired_windows(directory)
    )


def enrolled(directory, qualification):
    study = speech_replay(directory)
    study["costs"] = load(directory / "costs.json")
    batch = load(directory / "evaluation.json")
    first = batch["windows"][0].get("warmResults") or []
    guard = load(directory / "evaluation-guard.json")
    require(guard["rc"] == 0 and not guard["reason"] and guard["samples"], "aborted speech evaluation")
    resources = [w[k] for w in batch["windows"] for k in ("before", "after")]
    load_values = [sample["load"] for sample in resources]
    study["opening"] = {
        "peakMiB": max(s[1] for s in guard["samples"]) / 2**20,
        "maxSwapGrowthMiB": max(0, max(s[2] for s in guard["samples"])) / 2**20,
        "load": [min(load_values), max(load_values)],
        "supply": sorted({s["powerSource"] for s in resources}),
        "thermalMax": max(s["thermal"] for s in resources),
        "verificationMS": batch["verificationMS"],
        "loadMS": batch["loadMS"],
        "firstMS": first[0]["elapsedMS"] if first else None,
    }
    for group in study["groups"]:
        windows = [
            w
            for w in batch["windows"]
            if (w["trial"]["arm"], w["trial"]["goal"]) == (group["arm"], group["goal"])
        ]
        require(len(windows) == 3, "missing stage breakdown")
        group["stages"] = {
            name: median(fmean(r.get(name, 0) for r in w["results"]) for w in windows)
            for name in ("featureMS", "encoderMS", "prefillMS", "decodeMS", "schedulerMS")
        }
    study["qualification"] = qualification
    require(
        study["plan"] == study["costs"]["plan"] == qualification["plan"]
        and study["costs"]["preparation"] == qualification["preparation"],
        "wrong enrollment costs",
    )
    require(
        len(study["groups"]) == 10
        and all(
            g["calibrated"] == g["requests"] for g in study["groups"] if g["arm"] in ("frozen", "dynamic")
        ),
        "unqualified native comparison",
    )
    return study


def encoders(directory, reloads):
    d = load(directory / "audit.json")
    d["cache"] = []
    for group_index, path in enumerate(reloads, 1):
        attempts = (path / "attempts.jsonl").read_text().splitlines()
        require(len(attempts) >= 2, "cache probe needs a second process")
        for index, line in enumerate(attempts):
            row = json.loads(line)
            require(
                row["length"] == 1024
                and row["kind"] == "original"
                and row["device"] == "ane"
                and row["status"] == "passed"
                and row["exitCode"] == 0
                and row["attempt"] == index
                and row["checks"] > 0
                and row["loadMS"] > 0
                and 0 <= row["worst"] < 0.005,
                "invalid cache probe",
            )
            d["cache"].append(
                {
                    k: row[k]
                    for k in ("attempt", "loadMS", "source", "repair", "recovered", "worst", "checks")
                }
            )
            d["cache"][-1]["batch"] = group_index
    require(len(d["cache"]) >= 4, "not enough cache probes")
    rows = list(csv.DictReader((directory / "windows.csv").open()))
    groups = {}
    for route, record in d["variants"].items():
        group = [r for r in rows if r["route"] == route]
        require(len(group) == 3, "missing graph rounds")
        groups[route] = {}
        for k in ["ms", "mj", "chip", "cpu", "gpu", "ane"]:
            values = [float(r[k]) for r in group]
            groups[route][k] = {"min": min(values), "median": median(values), "max": max(values)}
            if k in record:
                require(record[k] == median(values), "mismatched graph medians")
    d["groups"] = groups
    return d


def paired(directory, transfer, plan):
    if not directory:
        return None
    d = load(directory / "audit.json")
    protocol = load(directory / "protocol.json")
    split = load(directory / "split.json")
    history = load(transfer / "split.json")
    require(
        not d["mismatches"]
        and d["windows"] == 18
        and d["readers"] >= 20
        and not set(split["identities"]).intersection(history["identities"] + history["priorReaders"])
        and not set(split["audio"]).intersection(history["audio"] + history["priorAudio"])
        and protocol["plan"] == plan
        and protocol["routes"] == d["routes"],
        "invalid follow-up",
    )
    d["accuracy"] = load(directory / "accuracy.json")
    with (directory / "windows.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    require(len(cases) == d["windows"] and not d["accuracy"]["failures"], "incomplete comparison")
    d["order"] = protocol["order"]
    d["rounds"] = [
        {r["arm"]: {k: float(r[k]) for k in ("ms", "mj", "chip")} for r in cases if int(r["round"]) == i}
        for i in range(6)
    ]
    return d


def decode_study(folder):
    study = load(folder / "audit.json")
    with (folder / "windows.csv").open() as records:
        compared = [
            r
            for r in csv.DictReader(records)
            if r["phase"] == "evaluation" and r["arm"] in ("frozen", "dynamic")
        ]
    for item in study["groups"]:
        if not item["label"].startswith("dynamic/"):
            continue
        goal = item["label"].split("/")[1]
        rows = [r for r in compared if r["goal"] == goal and int(r["steps"]) == item["steps"]]
        groups = {
            arm: {int(r["round"]): r for r in rows if r["arm"] == arm} for arm in ("frozen", "dynamic")
        }
        left, right = groups["frozen"], groups["dynamic"]
        require(
            set(left) == set(right) and len(left) in (3, 5) and 2 * len(left) == len(rows),
            "unmatched controllers",
        )
        item["paired"] = [
            {
                "round": idx,
                "frozen": {k: float(left[idx][k]) for k in ("ms", "mj", "cpu", "chip")},
                "dynamic": {k: float(right[idx][k]) for k in ("ms", "mj", "cpu", "chip")},
                "choices": json.loads(right[idx]["choices"]),
                "gains": {k: 100 * (1 - float(right[idx][k]) / float(left[idx][k])) for k in ("ms", "mj")},
            }
            for idx in sorted(left)
        ]
        for k in ("ms", "mj"):
            require(
                abs(median(row["dynamic"][k] for row in item["paired"]) - item[k]["median"]) < 1e-6,
                "changed study cost",
            )
    return study


def client_evidence(folder):
    if not folder:
        return None
    samples = []
    for case in ("external-graph", "external-speech-1", "external-speech-2"):
        report = load(folder / (case + "-guard.json"))
        require(report["rc"] == 0 and not report["reason"], "client failed")
    for run in (1, 2):
        data = load(folder / f"process-{run}.json")
        require(
            [x["name"] for x in data] == ["uncalibrated", "performance", "energy"]
            and [x["calibrated"] for x in data] == [False, True, True]
            and [x["reuse"]["decoder"] for x in data] == ["prepared", "memory", "memory"],
            "missing independent client controls",
        )
        for x in data:
            samples.append(
                {
                    "run": run,
                    "goal": x["name"],
                    "route": x["route"],
                    "reuse": x["reuse"]["decoder"],
                    "source": x["source"]["decoder"],
                    "openMS": x["openMS"],
                    "requestMS": x["requestMS"],
                }
            )
    return samples


def indexed_evidence(folder):
    if not folder:
        return None
    rows = load(folder / "audit.json")
    require(rows["windows"] == 48 and rows["checks"] == 22 and rows["samples"] >= 480, "text enrollment")
    for n in ("8", "32"):
        choices = rows["choices"][n]
        require(
            len(rows["medians"][n]) == 8
            and set(choices) == {"performance", "energy", "balanced"}
            and all(x in rows["medians"][n] for x in choices.values()),
            "invalid text route",
        )
    return rows


def build(args):
    root = args.report
    natural = speech(root)
    longer = speech(root / "long")
    coverage = speech_replay(args.coverage)
    qualification = load(args.strict / "calibration-audit.json")
    strict = enrolled(args.strict, qualification)
    transfer = enrolled(args.transfer, qualification)
    corrected = enrolled(args.corrected, qualification) if args.corrected else None
    if corrected:
        for name in ("plan.json", "selection.json", "protocol.json", "evaluation-schedule.json"):
            require(
                (args.corrected / name).read_bytes() == (args.strict / name).read_bytes(),
                "repeated comparison changed inputs, plan or controls",
            )
    transfer["accuracy"] = load(args.transfer / "accuracy.json")
    source = load(args.transfer / "split.json")
    transfer["speakers"] = source["speakers"]
    transfer["seconds"] = sum(source["seconds"])
    checks = load(args.embeddings / "audit.json")
    require(
        checks["plan"] == strict["plan"]
        and not checks["failures"]
        and checks["rows"] == natural["total"] + longer["total"] + transfer["speakers"]
        and strict["parent"] == transfer["parent"]
        and not transfer["accuracy"]["failures"]
        and natural["baseline"] == transfer["accuracy"]["reference"],
        "failed independent checks",
    )
    release = None
    if args.release:
        require(args.paired, "missing two-window gate")
        release = enrolled(args.release, qualification)
        group = load(args.release / "split.json")
        release.update(
            speakers=group["speakers"],
            seconds=sum(group["seconds"]),
            accuracy=load(args.release / "accuracy.json"),
            vectors=load(args.release / "numerics.json"),
        )
        verdict = load(args.release / "protocol.json")["confirmation"]
        release["unanimous"] = verdict["unanimous"]
        require(
            release["plan"] == strict["plan"]
            and not release["accuracy"]["failures"]
            and release["speakers"] >= 20
            and not release["vectors"]["system"]["above"]
            and not release["vectors"]["gpu"]["above"]
            and release["unanimous"] == load(args.paired / "audit.json")["meetsDecisionRule"],
            "unverified final reader comparison",
        )
    drift = speech_replay(args.drift)
    feedback = speech_replay(args.feedback)
    require(
        natural["model"] == longer["model"]
        and natural["baseline"] == longer["baseline"]
        and natural["plan"]
        == coverage["parent"]
        == drift["parent"]
        == feedback["parent"]
        == strict["parent"]
        and coverage["plan"] == longer["plan"],
        "different model, reference or parent",
    )
    decoder = decode_study(args.decoder)
    confirm = decode_study(args.confirm)
    require(decoder["relativeL2"] < 0.005 and confirm["relativeL2"] < 0.005, "decode failed")
    original, second = [load(p / "protocol.json") for p in (args.decoder, args.confirm)]
    require(second == dict(original, confirmation=True), "confirmation changed participants")
    require(
        load(args.decoder / "plan.json")["table"]["identity"]
        == load(args.confirm / "plan.json")["table"]["identity"],
        "different confirmation workload",
    )
    live = None
    if args.live:
        live = load(args.live / "audit.json")
        require(
            live["plans"] == [decoder["plan"], confirm["plan"]]
            and live["relativeL2"] < 0.005
            and live["windows"] == 96
            and len(live["comparisons"]) == 4,
            "wrong feedback comparisons",
        )
        with (args.live / "windows.csv").open() as stream:
            live["cases"] = list(csv.DictReader(stream))
        require(len(live["cases"]) == live["windows"], "missing live windows")
    repeat = None
    if args.repeat:
        repeat = load(args.repeat / "audit.json")
        require(
            live is not None
            and repeat["plans"] == live["plans"]
            and repeat["relativeL2"] < 0.005
            and repeat["windows"] == 144
            and len(repeat["comparisons"]) == 4
            and all(len(row["repeat"]["pairs"]) == 12 for row in repeat["comparisons"]),
            "wrong repeated frozen comparison",
        )
    shared = None
    if args.shared:
        shared = load(args.shared / "audit.json")
        require(
            repeat is not None
            and repeat["plans"] == shared["plans"]
            and shared["relativeL2"] < 0.005
            and shared["windows"] == 192
            and len(shared["comparisons"]) == 4
            and all(len(row["shared"]["pairs"]) == 12 for row in shared["comparisons"]),
            "wrong chip power comparison",
        )
    double = None
    if args.duplicate:
        require(release is not None, "control run needs a completed final study")
        double = load(args.duplicate / "audit.json")
        require(
            double["plan"] == release["plan"]
            and double["source"] == hashlib.sha256((args.release / "audit.json").read_bytes()).hexdigest()
            and double["windows"] == 50
            and double["calls"] == 50 * release["speakers"]
            and double["warmups"] >= 600
            and double["samples"] >= 500
            and set(double["controls"]) == {"reference", "manual"}
            and all(len(row["pairs"]) == 10 for row in double["controls"].values()),
            "wrong speech energy controls",
        )
    stopped = []
    if args.diagnostics:
        for name in ("system-probe", "system2-probe", "specialize", "system3"):
            guard = load(args.diagnostics / (name + "-guard.json"))
            rows = guard["samples"]
            require(guard["rc"] and guard["reason"] and rows, "missing memory guard")
            stopped.append(
                {
                    "name": name,
                    "peak": max(r[1] for r in rows) / 2**20,
                    "swap": max(r[2] for r in rows) / 2**20,
                    "seconds": rows[-1][0],
                    "reason": guard["reason"],
                }
            )
    session = load(args.competition / "contention.json")
    require(session["plan"] == decoder["plan"] and session["enforced"], "unmatched budget study")
    return {
        "natural": natural,
        "client": client_evidence(args.client),
        "text": indexed_evidence(args.text),
        "release": release,
        "duplicate": double,
        "live": live,
        "repeat": repeat,
        "shared": shared,
        "stopped": stopped,
        "longer": longer,
        "coverage": coverage,
        "strict": strict,
        "transfer": transfer,
        "corrected": corrected,
        "checks": checks,
        "paired": paired(args.paired, args.transfer, strict["plan"]),
        "drift": drift,
        "feedback": feedback,
        "encoder": encoders(args.encoder, args.reloads),
        "decoder": decoder,
        "confirm": confirm,
        "session": session,
    }


def render(doc):
    payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    html = Path(__file__).with_suffix(".html").read_text()
    return html.replace("/*DATA*/null", payload.replace("<", r"\u003c").replace(">", r"\u003e"))


def check_paired_display(tab, data, goal):
    """Compare rendered percentages with independent pairing of the raw rounds."""
    arms = ("reference", "manual", "fixed", "frozen", "dynamic")
    field = "ms" if goal == "performance" else "mj"
    rows = {
        arm: [
            item[field]
            for item in sorted(data["rounds"], key=lambda r: r["round"])
            if item["arm"] == arm and item["goal"] == goal
        ]
        for arm in arms
    }
    require(all(len(row) == 3 for row in rows.values()), "incomplete display data")

    def within_rounding(text, expected):
        return text.endswith("%") and abs(float(text[:-1]) - expected) <= 0.005001

    for reference in arms[:-1]:
        tab.locator("#baseline").select_option(reference)
        summary = tab.locator("#speech tbody tr td:last-child").all_text_contents()
        rounds = tab.locator("#rounds tbody tr").evaluate_all(
            "(items)=>items.map(row=>Array.from(row.cells,cell=>cell.textContent).slice(4))"
        )
        for arm, shown, trail in zip(arms, summary, rounds, strict=True):
            if arm == reference:
                require(shown == "对照" and trail == ["对照"] * 3 + ["—"], "wrong reference row")
                continue
            pairs = [100 * (1 - new / old) for new, old in zip(rows[arm], rows[reference], strict=True)]
            require(
                within_rounding(shown, median(pairs))
                and all(
                    within_rounding(text, raw)
                    for text, raw in zip(trail, [*pairs, median(pairs)], strict=True)
                ),
                f"incorrect paired display for {arm} vs {reference} on {goal}",
            )


def check_browser(root, chromium):
    from playwright.sync_api import sync_playwright

    errors, requests = [], []
    dataset = load(root / "overview.json")
    has_followup = bool(dataset.get("paired"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium)
        for width, height in ((1440, 960), (390, 844)):
            tab = browser.new_page(viewport={"width": width, "height": height}, offline=True)
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("request", lambda r: requests.append(r.url))
            tab.goto((root / "overview.html").resolve().as_uri())
            for study in tab.locator("#dataset option").evaluate_all("(xs) => xs.map(x=>x.value)"):
                tab.locator("#dataset").select_option(study)
                for goal in ("energy", "performance"):
                    tab.locator("#goal").select_option(goal)
                    check_paired_display(tab, dataset[study], goal)
                    require(tab.locator("#speech tbody tr").count() == 5, "speech table")
                    require(tab.locator("#takeaway").inner_text(), "missing comparison")
                    native = study in ("release", "transfer", "strict", "corrected")
                    require(tab.locator("#native").is_visible() == native, "wrong study details")
                    if native:
                        require(
                            tab.locator("#shapes tbody tr").count() >= 1
                            and tab.locator("#cost").inner_text(),
                            "no preparation costs",
                        )
                    require(tab.locator("#check tbody tr").count() == 4, "encoder checks")
                    block = tab.locator("main").text_content()
                    require("undefined" not in block and "NaN" not in block, "missing fields")
            for study in ("decoder", "confirm"):
                tab.locator("#run").select_option(study)
                for steps in ("1", "16"):
                    for goal in ("performance", "energy"):
                        tab.locator("#steps").select_option(steps)
                        tab.locator("#target").select_option(goal)
                        for phase in ("firstMS", "decodeMS", "prefillMS", "estimateMS", "ms"):
                            tab.locator("#phase").select_option(phase)
                            require(tab.locator("#layer tbody tr").count() >= 4, "decoder comparison")
            require(tab.locator("#rounds tbody tr").count() == 5, "speech cycles")
            require(
                tab.locator("#frontier .point").count() == 12
                and tab.locator("#compared tbody tr").count() == 5,
                "trade-off chart",
            )
            tab.locator("#featured").select_option("full/gpu")
            require("mJ" in tab.locator("#pointInfo").inner_text(), "route details")
            require(tab.locator("#feedback tbody tr").count() == 3, "feedback")
            require(
                tab.locator("#cache tbody tr").count() == len(dataset["encoder"]["cache"]), "cache series"
            )
            require(tab.locator("#followup").is_visible() == has_followup, "paired section")
            if has_followup:
                require(
                    tab.locator("#paired-rows tbody tr").count() == 6
                    and tab.locator("#paired-summary tbody tr").count() == 3,
                    "paired cases",
                )
            if dataset.get("release"):
                require(tab.locator("#generalization tbody tr").count() == 2, "independent results")
            if dataset.get("duplicate"):
                require(tab.locator("#duplicate-summary tbody tr").count() == 2, "energy reference")
                for name in ("manual", "reference"):
                    tab.locator("#duplicate-choice").select_option(name)
                    require(tab.locator("#duplicate-trace tbody tr").count() == 10, "missing repetitions")
                    actual = tab.locator("#duplicate-trace tbody tr td:nth-child(2)").all_text_contents()
                    expected = dataset["duplicate"]["controls"][name]["pairs"]
                    require(
                        all(
                            abs(float(x) - y["a"]) <= 0.005001
                            for x, y in zip(actual, expected, strict=True)
                        ),
                        "incorrect control trace",
                    )
            if dataset.get("live"):
                require(tab.locator("#live-summary tbody tr").count() == 4, "live comparison")
                require(tab.locator("#live-track tbody tr").count() == 12, "live trace")
            if dataset.get("repeat"):
                require(tab.locator("#repeat-summary tbody tr").count() == 4, "repeated comparison")
                require(tab.locator("#repeat-track tbody tr").count() == 12, "repeated trace")
            if dataset.get("shared"):
                require(tab.locator("#shared-summary tbody tr").count() == 4, "power filter summary")
                for plan in ("decoder", "confirm"):
                    tab.locator("#run").select_option(plan)
                    for n in ("1", "16"):
                        tab.locator("#steps").select_option(n)
                        require(tab.locator("#shared-track tbody tr").count() == 12, "power filter detail")
                        focus = tab.locator("#shared-summary tr[data-focus='true'] td").all_text_contents()
                        require(
                            focus[:2] == ["复核" if plan == "confirm" else "初测", n], "wrong power group"
                        )
            if dataset.get("client"):
                require(tab.locator("#client-trace tbody tr").count() == 6, "external client")
            if dataset.get("text"):
                for n in ("32", "8"):
                    tab.locator("#indexed-length").select_option(n)
                    require(tab.locator("#indexed tbody tr").count() == 8, "indexed programs")
                    require(tab.locator("#indexed-notes").inner_text(), "indexed selection")
            if dataset.get("stopped"):
                require(tab.locator("#stops tbody tr").count() == 4, "guard attempts")
            body = tab.locator("body").inner_text()
            require("undefined" not in body and "NaN" not in body, "bad data")
            require(
                tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "page overflow"
            )
            for link in tab.locator("a[href]").evaluate_all(
                "(items)=>items.map(x=>x.getAttribute('href'))"
            ):
                require(link.startswith("#") or (root / link).is_file(), "broken link")
            print(width, tab.locator("#takeaway").inner_text())
            tab.close()
        browser.close()
    require(
        not errors and len(requests) == 2 and all(r.startswith("file://") for r in requests), str(errors)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    for name in (
        "coverage",
        "strict",
        "transfer",
        "embeddings",
        "feedback",
        "drift",
        "encoder",
        "decoder",
        "confirm",
        "competition",
    ):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument(
        "--corrected", type=Path, help="repeat on identical speech-v2 plan and input assignment"
    )
    cli.add_argument("--release", type=Path)
    cli.add_argument("--duplicate", type=Path)
    cli.add_argument("--shared", type=Path)
    cli.add_argument("--paired", type=Path)
    cli.add_argument("--live", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--client", type=Path)
    cli.add_argument("--text", type=Path)
    cli.add_argument("--diagnostics", type=Path)
    cli.add_argument("--reloads", nargs="+", required=True, type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--chromium")
    args = cli.parse_args()
    doc = build(args)
    html = render(doc)
    page = args.report / "overview.html"
    data = args.report / "overview.json"
    if args.verify:
        require(page.read_text() == html and load(data) == doc, "changed overview")
    else:
        page.write_text(html)
        store(data, doc)
    if args.chromium:
        check_browser(args.report, args.chromium)
