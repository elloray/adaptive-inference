"""Verify the standalone report offline against the numeric export on desktop and phone."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(report, chromium, previews=None):
    study = json.loads((report / "study.json").read_text())
    source = (report / "index.html").resolve().as_uri()
    errors = []
    if previews:
        previews.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium)
        for width, height in ((1440, 1050), (390, 844)):
            tab = browser.new_page(viewport={"width": width, "height": height}, offline=True)
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("request", lambda req: errors.append(req.url) if req.url != source else None)
            tab.goto(source)
            assert tab.locator("#cards .card").count() == 3
            if previews:
                tab.screenshot(path=previews / f"routing-{width}.png", full_page=True)
            for cohort, panel in study["panels"].items():
                tab.select_option("#panel", cohort)
                assert tab.locator("#shape option").count() == len(panel["classes"]) + 1
                for goal, result in panel["goals"].items():
                    tab.select_option("#goal", goal)
                    assert tab.locator("#metric").input_value() == study["protocol"]["metrics"][goal]
                    evidence = tab.locator("#feedback").inner_text()
                    observations = sum(r["latencyObservations"] for r in result["arms"]["dynamic"]["windows"])
                    if goal == "performance":
                        assert str(observations) in evidence
                    else:
                        assert observations == 0 and "未向运行中的控制器提供" in evidence
                    text = tab.locator("#room").inner_text().replace(",", "")
                    assert f"{panel['trainingRoom'][goal]['lowest']:.2f}" in text
                    if cohort == "transfer":
                        evidence = study["movements"][cohort][goal]
                        assert "探索" in tab.locator("#description").inner_text()
                        assert tab.locator("#placement").is_visible()
                        for key, style in (("dynamic", "dynamic"), ("frozen", "control")):
                            tab.select_option("#control", "frozen")
                            cells = tab.locator(f"#moves tr.{style} td").all_inner_texts()
                            v = evidence[key]
                            assert cells[:4] == [
                                str(v["changes"]),
                                str(v["withinClass"]),
                                f"{v['longAfter']} / {v['changes']}",
                                f"{v['longSame']} / {v['unchanged']}",
                            ]
                            assert abs(float(cells[4].replace(",", "")) - v["maxEncoderMS"]) <= 0.05001
                    else:
                        assert tab.locator("#placement").is_hidden()
                    if "repeatability" in study:
                        options = [x for x in study["repeatability"]["choices"] if x["goal"] == goal]
                        rows = tab.locator("#choices tbody tr")
                        assert tab.locator("#repeat").is_visible() and rows.count() == len(options)
                        for i, option in enumerate(options):
                            values = rows.nth(i).locator("td").all_inner_texts()
                            assert values[:2] == [
                                option[k].replace("/ane/", " · ") for k in ("first", "repeat")
                            ]
                            for j, field in enumerate(("firstOnRepeat", "repeatOnRepeat")):
                                assert (
                                    abs(float(values[2 + j].replace(",", "")) - option[field]) < 0.00501
                                )
                            assert ("未变" in values[-1]) != option["changed"]
                    else:
                        assert tab.locator("#repeat").is_hidden()
                    for name, changes in result["paired"].items():
                        tab.select_option("#control", name)
                        factors = result["energyFactors"][name]
                        sentence = tab.locator("#factors").inner_text().replace(",", "")
                        for amount in factors.values():
                            assert f"{amount:.1f}" in sentence
                        for metric, delta in changes.items():
                            tab.select_option("#metric", metric)
                            assert tab.locator("#plot rect").count() == 12
                            assert tab.locator("#raw tbody tr").count() == 24
                            actual = tab.locator("#summary em").inner_text().strip("%")
                            assert abs(float(actual) - delta["median"]) <= 0.00501
                            assert tab.locator("#table tbody tr").count() == 6
                            assert tab.locator("#table tr.dynamic").count() == 1
                            assert tab.locator("#table tr.control").count() == 1
                    for size in panel["classes"]:
                        tab.select_option("#shape", size)
                        assert tab.locator("#breakdown .progress").count() == 6
                        n = result["arms"]["dynamic"]["classes"][size]["n"]
                        assert str(n) in tab.locator("#selection").inner_text()
                        assert "减动态" in tab.locator("#stageDelta").inner_text()
                        text = tab.locator("body").inner_text()
                        assert not any(t in text for t in ("NaN", "undefined", "Infinity", "__DATA__"))
                        assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            tab.close()
        browser.close()
    if errors:
        raise ValueError(errors)
    print(
        "Verified local-only report, 2 viewport sizes and all panel, goal, control, metric and class selectors"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--chromium")
    cli.add_argument("--previews", type=Path)
    flags = cli.parse_args()
    verify(flags.report, flags.chromium, flags.previews)
