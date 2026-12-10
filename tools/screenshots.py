"""
Take screenshots of the running dashboard and of the interactive map for the report.

    streamlit run app/streamlit_app.py            # in one terminal
    python tools/screenshots.py [--url http://localhost:8501]

Uses Playwright with the locally installed Microsoft Edge (or Chrome).
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "screenshots"


def wait_streamlit(page, extra_ms=4000):
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=90_000)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180_000)
    page.wait_for_timeout(extra_ms)


def main(url):
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = None
        for ch in ("msedge", "chrome"):
            try:
                browser = p.chromium.launch(channel=ch)
                break
            except Exception:
                continue
        if browser is None:
            raise SystemExit("Edge or Chrome is required")
        page = browser.new_page(viewport={"width": 1500, "height": 950}, device_scale_factor=1)
        shots = [("home", "screenshot_dashboard_home.png", False),
                 ("saved", "screenshot_dashboard.png", False),
                 ("saved", "screenshot_dashboard_full.png", True),
                 ("analyse", "screenshot_dashboard_analyse.png", False)]
        for pg, name, full in shots:
            page.goto(f"{url}/?page={pg}")
            wait_streamlit(page)
            page.screenshot(path=str(OUT / name), full_page=full)
            print("->", OUT / name)
        html = ROOT / "outputs" / "interactive" / "geoguardian_map.html"
        if html.exists():
            page.goto(html.resolve().as_uri())
            page.wait_for_timeout(6000)
            page.screenshot(path=str(OUT / "screenshot_interactive_map.png"))
            print("->", OUT / "screenshot_interactive_map.png")
        browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    main(ap.parse_args().url)
