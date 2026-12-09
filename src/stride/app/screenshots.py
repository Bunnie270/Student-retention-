"""Screenshots of every page of the prototype, saved to results/screenshots/.

    python -m stride.app.screenshots

Starts its own copy of the app on a spare port, opens each page in a headless Chrome (the one
installed on this machine, driven by Playwright: `pip install playwright`, no browser download),
waits until the page has finished computing, and saves the whole page as a PNG:

  01_cohort                    students of a checkpoint ranked by risk, flags, routing
  02_student_highest_risk      risk over checkpoints, explanation breakdown, reasons, events
  03_student_fee_driven        the fee-driven worked case of T24
  04_student_one_term_setback  the anomaly-flag worked case of T24
  05_fairness_audit            the latest audit tables
  06_model_comparison          STRIDE next to the comparison models: cross-validation and holdout
  07_upload_institution_A      scores for the unseen upload set of the real layer
  08_upload_institution_B      scores for the unseen upload set of the simulated semesters
"""
from __future__ import annotations

import logging
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlencode

import pandas as pd

from stride import RESULTS_DIR, ROOT
from stride.app import dss as D

log = logging.getLogger(__name__)
OUT = RESULTS_DIR / "screenshots"
PORT, WIDTH = 8599, 1500


def shots() -> list[tuple[str, dict, list | None]]:
    """(file name, link parameters, files to upload) for every screenshot."""
    cases = {}
    for name in ("fee_driven_risk", "one_term_setback"):
        path = RESULTS_DIR / "thesis" / f"case_{name}.csv"
        if path.exists():
            key = pd.read_csv(path).query("key_checkpoint == 1").iloc[0]
            cases[name] = dict(page="Student", sem=int(key["sem_in_programme"]), checkpoint=key["checkpoint"], student=key["student_id"])
    out = [("01_cohort", dict(page="Cohort"), None), ("02_student_highest_risk", dict(page="Student"), None)]
    if "fee_driven_risk" in cases:
        out.append(("03_student_fee_driven", cases["fee_driven_risk"], None))
    if "one_term_setback" in cases:
        out.append(("04_student_one_term_setback", cases["one_term_setback"], None))
    out += [("05_fairness_audit", dict(page="Fairness audit"), None), ("06_model_comparison", dict(page="Model comparison"), None)]
    for number, s in zip(("07", "08"), D.load_config()["unseen"]["sets"]):
        folder = ROOT / "demo_uploads" / s["name"]
        if folder.exists():
            out.append((f"{number}_upload_{s['name'].split('_semester')[0]}", dict(page="Score uploaded students"),
                        [str(f) for f in sorted(folder.glob("*.csv"))]))
    return out


def wait_until_done(page, timeout: float = 180) -> None:
    """The app shows a status widget while a script run is in progress; wait until it has gone and stays gone."""
    page.wait_for_selector("h1", timeout=timeout * 1000)
    quiet, end = 0, time.time() + timeout
    while quiet < 4 and time.time() < end:
        busy = page.locator('[data-testid="stStatusWidget"]').count() + page.locator('[data-testid="stSpinner"]').count()
        quiet = 0 if busy else quiet + 1
        page.wait_for_timeout(500)


def capture(page, path) -> None:
    """Grow the window to the height of the page's content, so that the picture shows all of it."""
    height = page.evaluate("""() => { const m = document.querySelector('[data-testid="stMain"]') || document.body;
                                      return Math.max(m.scrollHeight, document.body.scrollHeight); }""")
    page.set_viewport_size({"width": WIDTH, "height": int(min(max(height + 40, 900), 14000))})
    page.wait_for_timeout(1500)
    wait_until_done(page)
    page.screenshot(path=str(path))
    page.set_viewport_size({"width": WIDTH, "height": 1000})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    base = f"http://localhost:{PORT}"
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "stride" / "app" / "main.py"),
                               "--server.headless", "true", "--server.port", str(PORT)], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                if urllib.request.urlopen(f"{base}/_stcore/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            for name, link, files in shots():
                page = browser.new_page(viewport={"width": WIDTH, "height": 1000}, color_scheme="light")
                page.goto(f"{base}/?{urlencode(link)}")
                wait_until_done(page)
                if files:
                    page.locator('input[type="file"]').set_input_files(files)
                    page.get_by_text("Students scored").wait_for(timeout=300_000)
                    wait_until_done(page)
                capture(page, OUT / f"{name}.png")
                page.close()
                log.info("saved %s.png", name)
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
