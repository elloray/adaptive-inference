"""Verify the standalone Qwen report with no HTTP access or application server."""
from itertools import product
import json
import os
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def verify_asr(page, report):
    assert page.locator("#quality tbody tr").count() == 3
    page.locator("summary").click()
    assert page.locator("#list tbody tr").count() == report["clips"]
    units = ["ms", "rtf"] + (["mj"] if report["meter"] else [])
    for i, (clip, stage, unit) in enumerate(product(report["measured"], ("encoder", "transcribe"), units), 1):
        page.select_option("#clip", clip)
        page.select_option("#stage", stage)
        page.select_option("#unit", unit)
        assert page.locator("#rates tbody tr").count() == 3
        assert page.locator("#chart .line").count() == 3
        for n, encoder in enumerate(("cpu", "gpu", "ane")):
            row, = [r for r in report["groups"] if (r["clip"], r["stage"], r["encoder"]) == (clip, stage, encoder)]
            if "round_counts" in row:
                counts = page.locator("#rates tbody tr").nth(n).locator("td").nth(3).inner_text()
                assert counts == " / ".join(map(str, row["round_counts"]))
                if min(row["round_counts"]) < 20:
                    assert "P95" in page.locator("#countWarning").inner_text()
                if "ms_change_pct" in row:
                    assert page.locator("#paired tbody tr").count() == 2
                    for j, field in enumerate(("ms_change_pct", "mj_change_pct"), 1):
                        if field in row:
                            cell = page.locator("#paired tbody tr").nth(n-1).locator("td").nth(j)
                            changes = [float(x.strip()[:-1]) for x in cell.inner_text().split("/")]
                            assert all(abs(a-b) <= .0501 for a,b in zip(row[field], changes, strict=True))
            value = page.locator("#chart em").nth(n).inner_text().split()[0]
            assert abs(float(value) - row[unit]) <= (.000051 if unit == "rtf" else .0051)
        assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
        rendered = page.locator("main").inner_text()
        assert all(bad not in rendered for bad in ("NaN", "undefined", "Infinity"))
    return i


def verify(path, browser, width):
    page = browser.new_page(offline=True, viewport=dict(width=width, height=920))
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: errors.append(req.url) if not req.url.startswith("file:") else None)
    page.goto(path.as_uri())
    report = json.loads(page.locator("#data").text_content())
    if "clips" in report:
        count = verify_asr(page, report)
        assert not errors, errors
        print(f"verified {count} ASR views offline at {width}px")
        page.close()
        return
    count = sum(c["qualified"] for c in report["checks"].values())
    assert page.locator("#check tbody tr").count() == len(report["checks"])
    assert page.locator("#check .bad").count() == len(report["checks"]) - count
    page.locator("summary").click()
    targets = ("stage", "length", "phase", "goal")
    metrics = dict(latency="ms", energy="mj", balanced="edp")
    combinations = product(("calibrate", "evaluate"), ("8", "32"),
                           ("request16", "prefill", "decode"), metrics)
    for i, values in enumerate(combinations, 1):
        for field, value in zip(targets, values):
            page.select_option("#" + field, value)
        stage, length, phase, goal = values
        metric = metrics[goal]
        rows = [r for r in report["summary"] if (r["stage"], str(r["length"]), r["phase"]) == values[:3]]
        costs = [r[metric] for r in rows if metric in r]
        assert page.locator("#chart .line").count() == count
        for name in ("perf", "power", "setup"):
            assert page.locator(f"#{name} tbody tr").count() == count
            assert page.locator(f"#{name} .winner").count() == bool(costs)
        if costs:
            displayed = page.locator("#callout strong").nth(1).text_content()
            assert abs(float(displayed.split()[0]) - min(costs)) <= .00051
        assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
        text = page.locator("main").inner_text()
        assert all(bad not in text for bad in ("NaN", "undefined", "Infinity"))
        assert not errors, errors
    print(f"verified {i} views offline at {width}px")
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        chromium = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        for width in (1200, 390):
            verify(Path(sys.argv[1]).resolve(), chromium, width)
        chromium.close()
