"""Builds docs/Bayan_Final_Report.pdf (HTML -> PDF with Chromium via Playwright).
Every result table is read from the executed notebooks and results/final/ in the repository.
    python docs/build/figs_final.py && python docs/build/build_final_report.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_common import SP, CSS, HEADER, FOOTER, Report
import chapters_a, chapters_b

R = Report()
chapters_a.build(R)
chapters_b.build(R)
doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Bayan — Final Project Report</title>"
       f"<style>{CSS}</style></head><body>{''.join(R.h)}</body></html>")
open(f"{SP}/report_final.html", "w").write(doc)
out = os.environ.get("BAYAN_REPORT_OUT", os.path.join(SP, "..", "Bayan_Final_Report.pdf"))
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(f"file://{SP}/report_final.html")
    pg.wait_for_timeout(1000)
    pg.pdf(path=out, format="A4", print_background=True, display_header_footer=True, header_template=HEADER,
           footer_template=FOOTER, margin={"top": "24mm", "bottom": "18mm", "left": "17mm", "right": "17mm"})
    b.close()
print(f"built {os.path.abspath(out)} · {R.nt} tables · {R.nf} figures")
