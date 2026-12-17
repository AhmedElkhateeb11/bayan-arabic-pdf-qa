"""Bayan — Streamlit demo. Talks to the model server (app/bayan_server.py), which holds the models.

    streamlit run app/bayan_app.py --server.port 8501
Environment: BAYAN_API (default http://127.0.0.1:8000).
"""
from __future__ import annotations

import html
import os
import time

import requests
import streamlit as st

API = os.environ.get("BAYAN_API", "http://127.0.0.1:8000")
REPO = "https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa"

st.set_page_config(page_title="بيان · Bayan", page_icon="📑", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Noto+Naskh+Arabic:wght@400;600;700&display=swap');
:root { --blue:#1f5fad; --teal:#2c7a6e; --ink:#1d2330; --muted:#5d6675; --rule:#e4e7ec; --soft:#f4f7fb; --amber:#b8893f; }
html, body, .stMarkdown p, .stMarkdown li, .stTextArea textarea, .stButton button p, .stFormSubmitButton button p,
[data-testid="stWidgetLabel"] p, [data-baseweb="select"] div, [data-baseweb="radio"] div, .stCaption, h1, h2, h3 {
  font-family: 'IBM Plex Sans Arabic', 'Noto Naskh Arabic', sans-serif; }
[data-testid="stMain"] .block-container { direction: rtl; text-align: right; max-width: 1180px; padding-top: 2.2rem; }
[data-testid="stSidebar"] { direction: rtl; text-align: right; background: var(--soft); }
.stTextArea textarea { direction: rtl; font-size: 1.05rem; line-height: 1.7; }
.hero h1 { font-family:'Noto Naskh Arabic', serif; color: var(--blue); font-size: 2.6rem; margin: 0; line-height: 1.2; }
.hero .sub { color: var(--muted); font-size: 1.05rem; margin-top: .2rem; }
.hero .pill { display:inline-block; direction:ltr; font-size:.78rem; color:var(--teal); border:1px solid #cfe3de; background:#eef7f4;
  border-radius: 999px; padding: 1px 10px; margin: 6px 0 0 6px; }
.answer { border: 1px solid var(--rule); border-right: 5px solid var(--teal); background: #fff; border-radius: 10px;
  padding: 18px 22px; font-family:'Noto Naskh Arabic', serif; font-size: 1.32rem; line-height: 2.0; color: var(--ink); }
.answer.abstain { border-right-color: var(--amber); background: #fffaf0; }
.answer.none { border-right-color: var(--muted); background: var(--soft); font-size: 1.05rem; }
.cites { margin-top: 10px; }
.cite { display:inline-block; background:#eaf1fb; color: var(--blue); border-radius: 8px; padding: 4px 10px; margin: 4px 0 0 8px;
  font-size: .92rem; }
.cite b { font-weight: 700; }
.meta { color: var(--muted); font-size: .86rem; margin-top: 8px; }
.meta span { margin-left: 14px; }
.passage { border:1px solid var(--rule); border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; background:#fff; }
.passage.cited { border-color: #a9cbc3; background: #f3faf8; }
.passage .head { font-size: .85rem; color: var(--muted); margin-bottom: 6px; }
.passage .head b { color: var(--blue); }
.passage .body { font-family:'Noto Naskh Arabic', serif; font-size: 1.02rem; line-height: 1.9; }
.ref { color: var(--muted); font-size: .92rem; }
.side-k { color: var(--muted); font-size: .82rem; } .side-v { font-weight: 600; direction: ltr; display:inline-block; }
</style>
""", unsafe_allow_html=True)


def api(method: str, path: str, timeout: float = 10, **kw):
    try:
        r = requests.request(method, API + path, timeout=timeout, **kw)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        return e


# ---------------------------------------------------------------- server state
health = api("GET", "/health", timeout=5)
if isinstance(health, Exception):
    st.error("خادم بيان لا يستجيب. شغّل خلية «تشغيل الخادم» في دفتر العرض ثم أعد تحميل الصفحة.")
    st.caption(f"{API} — {health}")
    st.stop()
H = health.json()
if H["status"] == "loading":
    st.info("يجري تحميل النماذج… ستظهر الواجهة تلقائيًا عند الجاهزية.")
    for line in H["log"][-6:]:
        st.caption(line)
    time.sleep(3)
    st.rerun()
if H["status"] == "error":
    st.error("تعذّر تحميل النماذج.")
    st.code("\n".join(H["log"][-15:]) or H["error"])
    st.stop()
INFO = H["info"]


@st.cache_data(show_spinner=False)
def examples():
    r = api("GET", "/examples")
    return [] if isinstance(r, Exception) else r.json()


@st.cache_data(show_spinner=False, max_entries=64)
def page_png(document_id: str, page: int):
    r = api("GET", f"/page/{document_id}/{page}", timeout=30)
    return None if isinstance(r, Exception) else r.content


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### الإعدادات")
    retriever = st.radio("طريقة الاسترجاع", ["hybrid", "bm25"],
                         format_func=lambda r: "هجين + إعادة ترتيب (النظام النهائي)" if r == "hybrid" else "BM25 (خط الأساس)")
    k = st.radio("عدد المقاطع التي يقرؤها النموذج", [5, 3], horizontal=True)
    compare = st.toggle("قارن مع خط الأساس BM25", value=False)
    fresh = st.toggle("إجابة جديدة (تجاهل الذاكرة المؤقتة)", value=False)
    st.divider()
    st.markdown("### النظام")
    mode = "كامل (GPU)" if INFO["mode"] == "full" else "الذاكرة المؤقتة فقط (بلا GPU)"
    rows = [("الوضع", mode), ("نموذج الإجابة", INFO["answer_model"]), ("المعالج", INFO.get("gpu") or "CPU"),
            ("إجابات محفوظة", f"{INFO['cached_answers']:,}"), ("الوثائق / المقاطع", f"{INFO['documents']} / {INFO['passages']:,}")]
    for a, b in rows:
        st.markdown(f"<div class='side-k'>{a}</div><div class='side-v'>{html.escape(str(b))}</div>", unsafe_allow_html=True)
    st.divider()
    st.markdown(f"[المستودع على GitHub]({REPO})")

# ---------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1>بيان</h1>
<div class="sub">اسأل بالعربية عن وثائق رسمية من منظمة الصحة العالمية واليونسكو والويبو والاتحاد الدولي للاتصالات، واحصل على إجابة موثّقة برقم الصفحة.</div>
<span class="pill">24 Arabic PDFs · 6,729 passages</span><span class="pill">BM25 + e5 + GATE → reranker → Qwen3.5</span><span class="pill">text layer only — no OCR</span>
</div>""", unsafe_allow_html=True)
st.write("")

EX = examples()
if "question" not in st.session_state:
    st.session_state.question = ""
if EX:
    labels = {e["id"]: f"[{e['type']}] {e['question']}" for e in EX}
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    pick = c1.selectbox("أمثلة جاهزة", [""] + [e["id"] for e in EX],
                        format_func=lambda i: "اختر سؤالًا جاهزًا…" if not i else labels[i])
    if c2.button("استخدمه", use_container_width=True, disabled=not pick):
        st.session_state.question = next(e["question"] for e in EX if e["id"] == pick)
        st.session_state.example = pick
        st.rerun()

with st.form("ask", border=False):
    q = st.text_area("سؤالك", key="question", height=90, placeholder="مثال: ما مدة حماية حق المؤلف؟")
    go = st.form_submit_button("اسأل بيان", type="primary")


def ask(question: str, retr: str):
    r = api("POST", "/ask", timeout=600, json={"question": question, "k": k, "retriever": retr, "use_cache": not fresh})
    if isinstance(r, Exception):
        return {"error": str(r)}
    return r.json()


if go and q.strip():
    with st.spinner("يبحث بيان في الوثائق ويكتب الإجابة…"):
        st.session_state.result = ask(q.strip(), retriever)
        st.session_state.baseline = ask(q.strip(), "bm25") if compare and retriever != "bm25" else None
        ex = next((e for e in EX if e["question"] == q.strip()), None)
        st.session_state.reference = ex


def pg(item: dict) -> str:
    """The page number printed in the document; the file position if unknown."""
    return str(item.get("printed_page") or item["page"])


def answer_card(res: dict, title: str = ""):
    if res.get("error"):
        st.error(res["error"])
        return
    if title:
        st.markdown(f"**{title}**")
    if res.get("status") == "no_gpu":
        st.markdown("<div class='answer none'>لا يتوفر GPU الآن، وهذا السؤال غير محفوظ في الذاكرة المؤقتة؛ "
                    "تظهر أدناه المقاطع التي وجدها BM25 دون إجابة مولّدة.</div>", unsafe_allow_html=True)
    else:
        cls = "answer abstain" if res["abstained"] else "answer"
        st.markdown(f"<div class='{cls}' dir='rtl'>{html.escape(res['answer'] or '')}</div>", unsafe_allow_html=True)
        if res["citations"]:
            chips = "".join(f"<span class='cite'><b>[{c['n']}]</b> {html.escape(c['title'])} · صفحة {pg(c)}</span>"
                            for c in res["citations"])
            st.markdown(f"<div class='cites'>{chips}</div>", unsafe_allow_html=True)
    t = res.get("timings", {})
    bits = [f"الاسترجاع {t.get('retrieval_s', 0)} ث", f"التوليد {t.get('generation_s', 0)} ث"]
    bits.append("من الذاكرة المؤقتة ✓" if res.get("from_cache") else "إجابة جديدة")
    if res.get("repaired"):
        bits.append("أعيد توليدها مرة")
    st.markdown("<div class='meta'>" + "".join(f"<span>{b}</span>" for b in bits) + "</div>", unsafe_allow_html=True)
    if res.get("subquestions"):
        subs = " · ".join(html.escape(x) for x in res["subquestions"])
        st.markdown(f"<div class='meta' dir='rtl'>قُسّم السؤال للبحث إلى: {subs}</div>", unsafe_allow_html=True)


res = st.session_state.get("result")
if res:
    st.write("")
    base = st.session_state.get("baseline")
    if base:
        a, b = st.columns(2)
        with a:
            answer_card(res, "النظام النهائي (هجين + إعادة ترتيب)")
        with b:
            answer_card(base, "خط الأساس (BM25)")
    else:
        answer_card(res)
    ref = st.session_state.get("reference")
    if ref and ref.get("reference_answer"):
        st.markdown(f"<div class='ref'>الإجابة المرجعية في مجموعة التقييم ({ref['id']}): "
                    f"{html.escape(ref['reference_answer'])}</div>", unsafe_allow_html=True)

    if not res.get("error"):
        st.write("")
        tabs = st.tabs(["الصفحات المستشهد بها", "المقاطع المسترجعة", "التفاصيل التقنية"])
        with tabs[0]:
            cites = res.get("citations") or []
            if not cites:
                st.caption("لا توجد صفحات مستشهد بها (امتنع النظام عن الإجابة أو لم يستشهد بمقطع).")
            for c in cites:
                png = page_png(c["document_id"], c["page"])
                st.markdown(f"**[{c['n']}] {html.escape(c['title'])}** — {c['publisher']} — صفحة {pg(c)}"
                            + (f" (الصفحة {c['page']} في ملف PDF)" if pg(c) != str(c["page"]) else ""))
                if png:
                    st.image(png, width=620)
        with tabs[1]:
            cited = {c["n"] for c in res.get("citations") or []}
            for p in res.get("passages", []):
                cls = "passage cited" if p["n"] in cited else "passage"
                st.markdown(f"<div class='{cls}'><div class='head'><b>[{p['n']}]</b> {html.escape(p['title'])} · صفحة "
                            f"{pg(p)} · <span dir='ltr'>{p['passage_id']} · score {p['score']}</span></div>"
                            f"<div class='body' dir='rtl'>{html.escape(p['text'])}</div></div>", unsafe_allow_html=True)
        with tabs[2]:
            st.json({k_: res.get(k_) for k_ in ("model", "prompt", "retriever", "retrieval", "subquestions", "k",
                                                "from_cache", "problem", "repaired", "raw_output", "first_output",
                                                "timings", "created")})
