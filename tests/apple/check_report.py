"""Optional browser test for a generated benchmark report."""
from pathlib import Path
import os
import sys

from playwright.sync_api import sync_playwright


with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    page = browser.new_page(offline=True)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    assert not errors, errors
    page.wait_for_selector("#results tr", timeout=5000)
    for selector in ("mode", "task", "length", "phase", "goal", "baseline"):
        control = page.locator("#" + selector)
        for option in control.locator("option").all_text_contents():
            control.select_option(label=option)
            assert page.locator("#results tr").count()
            assert "NaN" not in page.locator("#results").inner_text()
            assert "undefined" not in page.locator("#route").inner_text()
    page.select_option("#mode", "evaluate")
    assert page.locator("tr.chosen").count() == 1
    print(page.locator("#route").inner_text())
    assert not errors, errors
    browser.close()
