# /// script
# dependencies = ["playwright==1.64.1"]
# ///
import json
import pathlib

from playwright.sync_api import sync_playwright

here = pathlib.Path(__file__).parent
data = json.loads((here / "data.json").read_text())
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(device_scale_factor=3)
    page.add_init_script(f"window.figData = {json.dumps(data)}")
    page.goto((here / "method_comparison.html").as_uri())
    page.wait_for_function("window.figDone === true")
    page.locator("#fig").screenshot(path=str(here / "method_comparison.png"))
    browser.close()
