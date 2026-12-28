"""Open the generated offline report with networking disabled. Optional development dependency."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--chromium")
    args = p.parse_args()
    errors, requests = [], []
    study = json.loads((args.report / "results.json").read_text())
    supplement = bool(study.get("extension"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        for width, height in ((1440, 960), (390, 844)):
            tab = browser.new_page(viewport={"width": width, "height": height}, offline=True)
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("request", lambda r: requests.append(r.url))
            tab.goto((args.report / "index.html").resolve().as_uri())
            assert tab.locator("#compare button").count() == 5
            assert tab.locator("#rounds tbody tr").count() == 3
            assert tab.locator("#probe tbody tr").count() == (6 if supplement else 8)
            assert "undefined" not in tab.locator("body").inner_text()
            assert "NaN" not in tab.locator("body").inner_text()
            assert tab.locator("#amortization").inner_text()
            if study.get("supplement") or supplement:
                path = tab.locator("#studies a").get_attribute("href")
                assert (args.report / path).is_file()
            for key, value in [
                ("goal", "energy"),
                ("base", "manual"),
                ("metric", "mj"),
                ("split", "evaluation"),
                ("length", "4" if supplement else "2"),
            ]:
                tab.locator("#" + key).select_option(value)
            for i in range(5):
                tab.locator("#compare button").nth(i).click()
                label = tab.locator("#compare button").nth(i).text_content()
                assert tab.locator("#detail").text_content().startswith(label)
                assert tab.locator("#rounds tbody tr").count() == 3
            assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            print(width, tab.locator("#insight").inner_text())
            tab.close()
        browser.close()
    assert not errors, errors
    assert len(requests) == 2 and all(r.startswith("file://") for r in requests), requests
