"""Run after build_final_report.py (needs poppler's pdftotext). Cross-checks every number in the final report against its sources: the Milestone 1 and 2 reports, the outputs of
all executed notebooks, and the files in results/ and data/eval/. Prints numbers that appear in no source."""
import glob, html, json, os, re, subprocess, sys
import pandas as pd
SP = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BAYAN_REPO", os.path.abspath(os.path.join(SP, "..", "..")))
NUM = re.compile(r"(?<![\w.\-/#])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\w\-]|\.\d)")

def nums(text):
    out = set()
    for m in NUM.finditer(text):
        i, d = m.group(1).replace(",", ""), m.group(2)
        out.add(f"{i}.{d}" if d else i)
    return out

src = set()
for f in [f"{SP}/../Bayan_Milestone1_Report.pdf", f"{SP}/../Bayan_Milestone2_Report.pdf"]:
    out = subprocess.run(["pdftotext", "-layout", f, "-"], capture_output=True, text=True, check=True).stdout
    src |= nums(out)
for nb in glob.glob(f"{REPO}/notebooks/*.ipynb"):
    for c in json.load(open(nb))["cells"]:
        src |= nums("".join(c.get("source", "")))
        for o in c.get("outputs", []):
            src |= nums("".join(o.get("text", "")))
            for k, v in o.get("data", {}).items():
                if k.startswith("text/"):
                    src |= nums(html.unescape(re.sub("<[^>]+>", " ", "".join(v))))
def add_val(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return
    if x != x:
        return
    for s in (f"{x:.3f}", f"{x:.2f}", f"{x:.1f}", f"{x:.0f}", f"{x * 100:.1f}", f"{x * 100:.0f}"):
        src.add(s.rstrip("0").rstrip(".") if "." in s else s)
        src.add(s)
for f in glob.glob(f"{REPO}/results/**/*.csv", recursive=True) + glob.glob(f"{REPO}/data/eval/*.csv") + [f"{REPO}/data/corpus_v1/manifest_v1.csv", f"{REPO}/data/corpus_v1/page_labels_v1.csv"]:
    for v in pd.read_csv(f).select_dtypes("number").values.ravel():
        add_val(v)
    src |= nums(open(f).read())
src |= nums(re.sub(r"(\d)s\b", r"\1 s", " ".join(open(nb).read() for nb in glob.glob(f"{REPO}/notebooks/*.ipynb"))))
src |= nums(open(f"{REPO}/requirements.txt").read())
for f in glob.glob(f"{REPO}/results/final/*.json"):
    src |= nums(open(f).read())
# numbers computed in the builder itself (differences between two sourced values)
extra = set(sys.argv[1:]) | {"0.095"}

doc = open(f"{SP}/report_final.html").read()
body = doc[doc.index("<body>"):]
heads = set(re.findall(r"<h[123][^>]*>\s*(\d+(?:\.\d+)?)", body)) | set(re.findall(r"§\s*(\d+(?:\.\d+)?)", body))
body = re.sub(r"<style.*?</style>|<svg.*?</svg>", " ", body, flags=re.S)
body = re.sub(r'href="[^"]*"|src="[^"]*"', " ", body)
text = html.unescape(re.sub(r"<[^>]+>", " ", body))
text = re.sub(r"https?://\S+|arXiv:\S+|\b\d+\(\d+\)", " ", text)
bad = {}
for m in NUM.finditer(text):
    i, d = m.group(1).replace(",", ""), m.group(2)
    n = f"{i}.{d}" if d else i
    if n in src or n in extra or n in heads or (not d and int(i) <= 20):
        continue
    bad.setdefault(n, text[max(0, m.start() - 60):m.end() + 30].replace("\n", " "))
print(f"{len(nums(text))} distinct numbers in the report; {len(bad)} not found in any source")
for n, ctx in sorted(bad.items(), key=lambda x: float(x[0])):
    print(f"  {n:>10}  … {ctx} …")
