"""Drive the real Gradio app in Chrome and capture it frame by frame.

Usage: python scripts/demo/record_app.py IMG [IMG ...]   -> outputs/demo/app/*.jpg
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/demo/app"
VW, VH, DSF = 620, 700, 1.6
URL = "http://127.0.0.1:7861"
CURSOR = """()=>{const c=document.createElement('div');c.id='cur';c.style.cssText=
'position:fixed;left:0;top:0;z-index:99999;pointer-events:none;width:26px;height:26px';
c.innerHTML='<svg width=26 height=26 viewBox="0 0 24 24"><path d="M4 2l16 11-7 1.2L9.5 21z" fill="#111" stroke="#fff" stroke-width="1.6"/></svg>';
document.body.appendChild(c)}"""


def ease(t):
    return t * t * (3 - 2 * t)


class Rec:
    def __init__(self, page):
        self.p, self.n, self.x, self.y = page, 0, 560, 640

    def snap(self, k=1):
        src = OUT / f"{self.n:04d}.jpg"
        self.p.screenshot(path=str(src), type="jpeg", quality=93)
        self.n += 1
        for _ in range(k - 1):
            shutil.copy(src, OUT / f"{self.n:04d}.jpg")
            self.n += 1

    def cur(self, x, y, s=1.0):
        self.x, self.y = x, y
        self.p.evaluate("([x,y,s])=>{document.getElementById('cur').style.transform="
                        "`translate(${x}px,${y}px) scale(${s})`}", [x, y, s])

    def move(self, loc, n=16):
        b = loc.bounding_box()
        tx, ty, sx, sy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, self.x, self.y
        for i in range(1, n + 1):
            e = ease(i / n)
            self.cur(sx + (tx - sx) * e, sy + (ty - sy) * e)
            self.snap()

    def press(self):
        for s in (0.85, 0.75, 0.9, 1):
            self.cur(self.x, self.y, s)
            self.snap()

    def scroll(self, to, n):
        a = self.p.evaluate("scrollY")
        for i in range(1, n + 1):
            self.p.evaluate("y=>window.scrollTo(0,y)", a + (to - a) * ease(i / n))
            self.snap()


def main(images):
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    env = {**os.environ, "GRADIO_SERVER_PORT": "7861", "PYTHONUTF8": "1", "GRADIO_ANALYTICS_ENABLED": "False"}
    srv = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env=env)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(URL, timeout=2)
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as pw:
            br = pw.chromium.launch(channel="chrome")
            pg = br.new_page(viewport={"width": VW, "height": VH}, device_scale_factor=DSF, color_scheme="light")
            pg.goto(URL)
            btn = pg.get_by_role("button", name="Count cells")
            btn.wait_for()
            pg.wait_for_timeout(2500)
            pg.add_style_tag(content="::-webkit-scrollbar{display:none} html{scroll-behavior:auto!important}")
            pg.evaluate(CURSOR)
            r = Rec(pg)
            r.cur(r.x, r.y)
            marks = {"start": 0}
            r.snap(10)
            r.move(pg.get_by_text("Click to Upload").first)
            r.press()
            pg.locator("input[type=file]").first.set_input_files(images)
            pg.wait_for_timeout(1500)
            marks["uploaded"] = r.n
            r.snap(14)
            box = pg.get_by_label("Sample ID")
            r.move(box, 12)
            r.press()
            box.fill("")
            for i in range(1, 8):
                box.fill("LAB-042"[:i])
                r.snap(2)
            by = btn.bounding_box()["y"]
            if by > VH - 90:
                r.scroll(by - VH + 140, 14)
            r.move(btn, 14)
            marks["click"] = r.n
            r.press()
            btn.click()
            for _ in range(6):
                r.snap()
            pg.get_by_text("Blood Cell Count Report").wait_for(timeout=60000)
            pg.wait_for_timeout(1800)
            top = lambda loc: loc.bounding_box()["y"] + pg.evaluate("scrollY")
            marks["results"] = r.n
            r.scroll(top(pg.get_by_text("Detections").first) - 20, 24)
            r.snap(34)
            marks["report"] = r.n
            r.scroll(top(pg.get_by_text("Blood Cell Count Report")) - 30, 24)
            r.snap(44)
            print(marks, "frames", r.n)
            br.close()
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output=True)


if __name__ == "__main__":
    main(sys.argv[1:])
