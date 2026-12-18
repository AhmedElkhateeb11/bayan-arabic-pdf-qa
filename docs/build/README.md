# Report builder

Builds `docs/Bayan_Final_Report.pdf` from the repository's own results, so every table is regenerated from the files it reports on.

| File | Role |
|---|---|
| `build_final_report.py` | assembles the chapters into `report_final.html` and prints it to PDF with headless Chromium |
| `report_common.py` | data loading (Milestone 2 notebook tables, `results/final/`), table and figure helpers, styles, header and footer |
| `chapters_a.py`, `chapters_b.py` | chapters 1–8 and 9–16 |
| `figs_final.py` | figures 6–8 of the final system, and copies of the Milestone 1 EDA figures from `m1img/` |
| `check_numbers.py` | lists every number in the report that appears in no source: the Milestone 1 and 2 reports, the executed notebooks, `results/` and `data/eval/` |
| `fig/` | figures; `fig1`–`fig5` are the Milestone 2 report figures, `demo_*.png` (if present) the demo screenshots |

```bash
pip install pandas matplotlib playwright && python -m playwright install chromium
python docs/build/figs_final.py
python docs/build/build_final_report.py   # writes docs/Bayan_Final_Report.pdf
python docs/build/check_numbers.py        # expects "0 not found in any source"
```

Fonts: Source Serif 4, Source Sans 3 and Noto Naskh Arabic, under the SIL Open Font License 1.1 (licence texts in `fonts/`). The logo belongs to Egypt University of Informatics.
