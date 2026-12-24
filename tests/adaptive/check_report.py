"""Optional offline check with the same Playwright dependency as the Core AI examples."""
import os
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

path = Path(sys.argv[1]).resolve()
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    for width in (1100, 390):
        page = browser.new_page(offline=True, viewport=dict(width=width, height=920))
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(path.as_uri())
        assert not errors, errors
        page.screenshot(path=str(path.with_name(f"check-{width}.png")))
        for menu in ("group", "metric", "length", "tensor"):
            for option in page.locator("#" + menu + " option").all():
                page.select_option("#" + menu, option.get_attribute("value"))
                assert page.locator("#compare tbody tr").count()
                assert page.locator("#check tbody tr").count() in (3, 12)
                assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
                for bad in ("NaN", "undefined"):
                    assert bad not in page.locator("main").inner_text()
        for option in page.locator("#case option").all():
            page.select_option("#case", option.get_attribute("value"))
            assert page.locator("#historical tbody tr").count()
        assert not errors, errors
        page.close()
        print("passed", width)
    browser.close()
