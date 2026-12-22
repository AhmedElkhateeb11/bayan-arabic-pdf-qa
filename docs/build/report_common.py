"""Shared pieces of the final report: data (read from the executed notebooks and results/final/), styles and HTML
helpers. Design as in the Milestone 1 and 2 reports (Source Serif 4 / Source Sans 3 / Noto Naskh Arabic; blue, teal,
gold)."""
import base64, html, io, json, os
import pandas as pd

SP = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BAYAN_REPO", os.path.abspath(os.path.join(SP, "..", "..")))
RES = f"{REPO}/results/final"
CODE = "https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa"
COLAB = "https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/"
esc = html.escape


# ---------------------------------------------------------------- data
def nb_tables(path):
    """Every HTML table in a notebook's outputs, in order."""
    nb = json.load(open(path)); out = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            h = o.get("data", {}).get("text/html")
            if h:
                t = pd.read_html(io.StringIO("".join(h).replace("&nbsp;", "")), index_col=0)[0]
                if isinstance(t.columns, pd.MultiIndex):
                    t.columns = t.columns.get_level_values(0)
                out.append(t)
    return out


M2T = nb_tables(f"{REPO}/notebooks/Milestone2_Notebook.ipynb")
SPLIT, BM25G, FUSG, E1, PUB, TYP, E2, E3, E4, E5, COMP = M2T[:11]
ERR = pd.read_csv(f"{REPO}/data/eval/error_analysis_v1.csv", dtype={"question_id": str})
CAT = json.load(open(f"{SP}/catnames.json"))
BA = pd.read_csv(f"{RES}/before_after_test.csv", index_col=0)
BYTYPE = pd.read_csv(f"{RES}/f1_by_type_test.csv", index_col=0)
FDEV = pd.read_csv(f"{RES}/final_dev.csv", index_col=0)
RFIX = pd.read_csv(f"{RES}/retrieval_fixes_dev.csv", index_col=0)
RFIXT = pd.read_csv(f"{RES}/retrieval_fixes_dev_by_type.csv", header=[0, 1], index_col=0)
MC = pd.read_csv(f"{RES}/model_comparison_dev.csv", index_col=0)
MCC = pd.read_csv(f"{RES}/model_comparison_checks.csv", index_col=0)
RCHK = pd.read_csv(f"{RES}/retrieval_check.csv", header=[0, 1], index_col=0)
M2NUM = pd.read_csv(f"{RES}/m2_reproduction_numeral_aware.csv", index_col=0)
FCAT = pd.read_csv(f"{RES}/m2_failures_by_category.csv")
RECHECK = pd.read_csv(f"{RES}/m2_failures_recheck.csv", dtype={"question_id": str}).set_index("question_id")
MANIFEST = pd.read_csv(f"{REPO}/data/corpus_v1/manifest_v1.csv")
PAGES = pd.read_csv(f"{REPO}/data/corpus_v1/page_labels_v1.csv", dtype={"printed_page": str})
FINAL = "Final · RAG-Hybrid k=5 · Qwen3.5-4B · prompt v2.1"
F7B = "Final · RAG-Hybrid k=5 · Qwen2.5-7B-Instruct · prompt v2.1"
F3B = "Final · RAG-Hybrid k=5 · Qwen2.5-3B-Instruct · prompt v2.1"
M2C = "Milestone 2 · RAG-Hybrid k=5 · Qwen2.5-3B-Instruct · prompt v1"


def answers(model):
    return pd.read_json(f"{RES}/answers_test_{model}.jsonl", lines=True, dtype={"question_id": str})


# ---------------------------------------------------------------- formatting
def f3(v):
    return "—" if pd.isna(v) else f"{v:.3f}"


def ar(s):
    return f'<span class="ar" dir="rtl">{esc(str(s))}</span>'


def clip(s, n=150):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n].rstrip() + " …"


class Report:
    """Collects HTML and numbers tables and figures continuously."""

    def __init__(self):
        self.h, self.nt, self.nf = [], 0, 0

    def add(self, s):
        self.h.append(s)

    def table(self, df, cols=None, fmt=f3, first="", bold_max=None, cls="num", idx_labels=None, caption=None,
              bold_min=None, wrap=None, bold_rowmax=False):
        cols = cols or list(df.columns)
        keep = " keep" if len(df) <= 12 else ""
        h = [f'<table class="{cls}{keep}"><thead><tr><th>{esc(first)}</th>' +
             "".join(f"<th>{esc(str(c))}</th>" for c in cols) + "</tr></thead><tbody>"]
        mx = {c: df[c].max() for c in (bold_max or [])}
        mn = {c: df[c].min() for c in (bold_min or [])}
        for i, (idx, r) in enumerate(df.iterrows()):
            lab = idx_labels[i] if idx_labels else idx
            cells = []
            for c in cols:
                v = r[c]
                s = fmt(v) if isinstance(v, (float, int)) and not isinstance(v, bool) else esc(str(v))
                rowbest = bold_rowmax and not pd.isna(v) and v == pd.to_numeric(r[cols], errors="coerce").max()
                if rowbest or (c in mx and not pd.isna(v) and v == mx[c]) or (c in mn and not pd.isna(v) and v == mn[c]):
                    s = f"<b>{s}</b>"
                cells.append(f"<td>{s}</td>")
            h.append(f"<tr><td>{esc(str(lab))}</td>{''.join(cells)}</tr>")
        h.append("</tbody></table>")
        if caption:
            h.append(self.caption(caption))
        out = "".join(h)
        return f'<div class="{wrap}">{out}</div>' if wrap else out

    def caption(self, text):
        self.nt += 1
        return f'<p class="note">Table {self.nt}. {text}</p>'

    def img(self, name, cap, cls=""):
        self.nf += 1
        return f'<figure class="{cls}"><img src="fig/{name}"><figcaption>Figure {self.nf}. {cap}</figcaption></figure>'

    def raw_figure(self, inner, cap):
        self.nf += 1
        return f'<figure>{inner}<figcaption>Figure {self.nf}. {cap}</figcaption></figure>'


# ---------------------------------------------------------------- styles
logo64 = base64.b64encode(open(f"{SP}/logo.png", "rb").read()).decode()
FONTS = f"{SP}/fonts"


def ff(fam, path, w, style="normal"):
    return f"@font-face{{font-family:'{fam}';src:url('file://{path}') format('woff2');font-weight:{w};font-style:{style};}}"


sans = f"{FONTS}/source-sans-3-latin-"
serif = f"{FONTS}/source-serif-4-latin-"
nask = f"{FONTS}/noto-naskh-arabic-arabic-"
FONTCSS = "".join([ff("SS3", sans + "400-normal.woff2", 400), ff("SS3", sans + "400-italic.woff2", 400, "italic"),
                   ff("SS3", sans + "600-normal.woff2", 600), ff("SS3", sans + "700-normal.woff2", 700),
                   ff("SR4", serif + "600-normal.woff2", 600), ff("SR4", serif + "700-normal.woff2", 700),
                   ff("Naskh", nask + "400-normal.woff2", 400), ff("Naskh", nask + "700-normal.woff2", 700)])

CSS = FONTCSS + """
@page { size: A4; margin: 24mm 17mm 18mm 17mm; }
:root { --blue:#1f5fad; --teal:#2c7a6e; --ink:#1d2330; --muted:#5d6675; --rule:#e4e7ec; --gold:#b8893f; --soft:#f4f7fb; }
html { font-family: 'SS3', 'Naskh', sans-serif; font-size: 9.6pt; color: var(--ink); line-height: 1.45; }
body { margin: 0; }
.ar { font-family: 'Naskh', 'SS3', serif; font-size: 1.02em; line-height: 1.55; unicode-bidi: isolate; }
h1 { font-family: 'SR4', serif; font-weight: 700; color: var(--blue); font-size: 15pt; margin: 18pt 0 6pt; padding-bottom: 4pt; border-bottom: 1px solid var(--rule); break-after: avoid; }
h2 { font-family: 'SR4', serif; font-weight: 600; color: var(--teal); font-size: 11.5pt; margin: 13pt 0 4pt; break-after: avoid; }
h3 { font-size: 10pt; font-weight: 700; margin: 9pt 0 3pt; color: var(--ink); break-after: avoid; }
p { margin: 3pt 0 6pt; }
.page { break-before: page; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 4pt; font-size: 8.4pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
table.keep { break-inside: avoid; }
table.lead2 td:nth-child(2), table.lead2 th:nth-child(2) { text-align: left; white-space: normal; }
.note { break-before: avoid; break-inside: avoid; }
th { background: var(--blue); color: #fff; font-weight: 600; text-align: left; padding: 4pt 5pt; vertical-align: bottom; }
td { padding: 3.4pt 5pt; border-bottom: 1px solid var(--rule); vertical-align: top; }
table.num td:not(:first-child), table.num th:not(:first-child) { text-align: right; white-space: nowrap; }
tr.sec td { background: var(--soft); font-weight: 700; }
tr.hl td { background: #eaf3ee; font-weight: 700; }
td.ok { color: var(--teal); font-weight: 700; text-align: center; }
td.no { color: #b04a44; font-weight: 700; text-align: center; }
figure { margin: 6pt 0 10pt; break-inside: avoid; }
figure img { width: 100%; }
figure.half img { width: 62%; display: block; margin: 0 auto; }
figure.shot img { border: 1px solid var(--rule); }
figcaption { font-size: 8.2pt; color: var(--muted); margin-top: 2pt; }
.note { color: var(--muted); font-size: 8.4pt; margin-top: 0; margin-bottom: 9pt; }
.box { background: var(--soft); border-left: 3px solid var(--blue); padding: 6pt 9pt; margin: 6pt 0 9pt; break-inside: avoid; }
.pending { background: #fff7e8; border: 1px dashed var(--gold); padding: 14pt; text-align: center; color: var(--muted); margin: 6pt 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; background: #f2f4f7; padding: 0 2pt; border-radius: 2pt; }
ul, ol { margin: 2pt 0 6pt 14pt; padding: 0; } li { margin: 1.5pt 0; }
a { color: var(--blue); }
.cover { height: 235mm; display: flex; flex-direction: column; justify-content: center; }
.kicker { color: var(--gold); font-weight: 700; letter-spacing: .08em; font-size: 8.6pt; text-transform: uppercase; }
.title { font-family: 'SR4', serif; font-weight: 700; color: var(--blue); font-size: 25pt; line-height: 1.12; margin: 6pt 0 6pt; }
.artitle { font-family: 'Naskh', serif; color: var(--teal); font-size: 20pt; direction: rtl; text-align: left; margin: 2pt 0 10pt; }
.sub { color: var(--muted); font-size: 11.5pt; margin-bottom: 18pt; }
table.info { font-size: 9.2pt; } table.info td:first-child { color: var(--muted); width: 30%; }
.toc { color: var(--muted); font-size: 8.4pt; border-top: 1px solid var(--rule); padding-top: 6pt; margin-top: 22pt; }
table.cases td { font-size: 7.9pt; }
table.cases td.ar { text-align: right; }
.k { font-weight: 700; color: var(--blue); }
.comp table { font-size: 7.4pt; } .comp td:first-child { white-space: nowrap; }
.kpis { display: flex; gap: 8pt; margin: 6pt 0 10pt; }
.kpi { flex: 1; background: var(--soft); border-top: 3px solid var(--blue); padding: 6pt 8pt; }
.kpi b { display: block; font-family: 'SR4', serif; font-size: 16pt; color: var(--blue); }
.kpi span { color: var(--muted); font-size: 8pt; }
.views td.ar { text-align: right; font-size: 8.6pt; }
"""

HEADER = f"""<div style="width:100%;font-family:'SS3',sans-serif;font-size:7.5pt;color:#5d6675;padding:0 17mm;display:flex;justify-content:space-between;align-items:flex-start;">
<span style="margin-top:9mm">Bayan — Final Project Report · Natural Language Processing Course</span>
<img src="data:image/png;base64,{logo64}" style="height:13mm;margin-top:5mm"></div>"""
FOOTER = """<div style="width:100%;font-family:'SS3',sans-serif;font-size:7.5pt;color:#5d6675;padding:0 17mm;display:flex;justify-content:space-between;">
<span>Egypt University of Informatics · Dr. Mona Abdelazim</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>"""
