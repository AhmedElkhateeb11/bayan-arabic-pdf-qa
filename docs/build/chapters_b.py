"""Chapters 9–16: experiments E1–E5, the final system (E6–E8), comparison, error analysis, demo, conclusions,
contributions, references."""
import os
import numpy as np
from report_common import *


def build(R: Report):
    add = R.add
    # ------------------------------------------------------------ 9 experiments E1–E5
    add('<h1>9. Experiments E1–E5 (Milestone 2)</h1>')
    add("<p>These experiments were run in <code>notebooks/Milestone2_Notebook.ipynb</code> on a Colab T4; the answer model was "
        "Qwen2.5-3B-Instruct with prompt v1. The final evaluation (§10) re-ran the retrieval and reproduced every number exactly.</p>")
    add("<h2>9.1 Hyperparameter tuning on the development set</h2>")
    bg = BM25G.copy(); bg.index = [f"k1 = {i}" for i in bg.index]; bg.columns = [f"b = {c}" for c in bg.columns]
    add("<p><b>BM25</b> (MRR@10 on dev). The best setting, k1 = 1.2 and b = 0.9, is used for every BM25 run; the grid is flat "
        "(0.56–0.59), so BM25 is not sensitive to these values on this corpus.</p>")
    add(R.table(bg, first="", fmt=lambda v: f"{v:.3f}", caption="BM25 grid on dev (MRR@10)."))
    fg = FUSG.copy().reset_index(drop=True)
    fg.index = [f"k = {int(a)}, lexical weight {b:g}" for a, b in zip(fg.rrf_k, fg.lexical_weight)]
    add("<p><b>RRF fusion</b> (dev). k = 20 with equal weights has the best MRR@10 and is used for M5; doubling the BM25 weight trades "
        "a little MRR for Recall@5.</p>")
    add(R.table(fg[["Recall@5", "Recall@10", "MRR@10"]], first="Setting", bold_max=["MRR@10"], caption="RRF fusion settings on dev."))

    add('<h2>9.2 E1 — Text representation comparison (RQ1)</h2>')
    add("<p><b>Objective.</b> Find which representation best retrieves the supporting passage for Arabic questions over imperfectly "
        "extracted PDFs. <b>Setup.</b> M1–M5 with dev-tuned settings, 161 answerable test questions, top 100 passages per question; "
        "M5 reranks the fused top 50.</p>")
    add(R.table(E1, first="Model", bold_max=list(E1.columns), caption="E1 retrieval quality on the test set."))
    add(R.img("fig1_e1.png", "E1 retrieval quality on the test set."))
    pub, typ = PUB.copy(), TYP.copy()
    short = {"M1 BM25 (baseline)": "M1 BM25", "M2 TF-IDF": "M2 TF-IDF", "M3 multilingual-e5-large": "M3 e5", "M4 GATE-AraBert-v1": "M4 GATE", "M5 Hybrid + reranker": "M5 Hybrid"}
    pub.columns = [short.get(c, c) for c in pub.columns]; typ.columns = [short.get(c, c) for c in typ.columns]
    fmtn = lambda v: f"{int(v)}" if float(v).is_integer() and v > 1 else f"{v:.3f}"
    add(R.table(pub, first="Publisher", fmt=fmtn, caption="E1 Recall@5 by publisher (n = answerable test questions)."))
    add(R.table(typ, first="Question type", fmt=fmtn, caption="E1 Recall@5 by question type."))
    add("""<p><b>Interpretation.</b> The advanced pipeline <b>M5 is clearly the best retriever</b>: Recall@1 0.758 against 0.534 for the
best single model, MRR@10 0.815, Recall@10 0.925. Among single models, multilingual-e5-large beats the BM25 baseline mainly deeper in
the ranking (Recall@5 0.789 vs 0.689), while their Recall@1 is almost equal (0.534 vs 0.522): BM25 wins when the question shares rare
terms with the passage, e5 recovers paraphrased questions. TF-IDF trails BM25 on every metric (MRR 0.502 vs 0.594), so BM25's
saturation and length normalisation matter. The Arabic-only GATE model is the weakest (MRR 0.453): it was trained for sentence
similarity, not question-to-passage retrieval, so being Arabic-specific does not compensate. <b>Multi-passage questions are hardest</b>
for every model (M5 Recall@5 0.667); list questions gain most from dense retrieval (BM25 0.529 → e5 0.824); numeric questions are easy
for lexical models (BM25 0.810) because numbers and names are exact-match cues. The WIPO guides are easiest (M5 0.970); WHO, with 100
of the 161 questions and long manuals of similar pages, is harder (0.870).</p>""")

    add('<h2>9.3 E2 — Impact of preprocessing (RQ2)</h2>')
    add("<p><b>Objective.</b> Measure how much the preprocessing changes retrieval for lexical and dense models. <b>Setup.</b> Same test "
        "questions. BM25 (k1 = 1.2, b = 0.9) on (a) the raw extracted text split on whitespace, (b) the normalised retrieval view, (c) "
        "the TF-IDF view with stop words removed and light stemming. multilingual-e5-large on the raw extracted text versus the clean text.</p>")
    e2 = E2.copy(); e2.index = ["BM25 · raw extracted text", "BM25 · normalised", "BM25 · normalised + stop words + stemming", "e5-large · raw extracted text", "e5-large · clean text"]
    add(R.table(e2, first="Configuration", caption="E2 effect of preprocessing (test set)."))
    add(R.img("fig2_e2.png", "E2 effect of preprocessing on Recall@1 and MRR@10."))
    add("""<p><b>Interpretation.</b> Preprocessing is decisive for lexical retrieval. BM25 on raw text reaches Recall@1 0.298 and MRR 0.363;
normalising alef, ya, ta marbuta, diacritics and tatweel raises these to 0.366 / 0.445, and stop-word removal with light stemming to
0.522 / 0.594 — <b>+75 % relative Recall@1</b>. Arabic attaches articles, prepositions and pronouns to words, so without stemming a
question word rarely matches the passage form. The dense model is much more robust (Recall@1 0.484 raw vs 0.534 clean) because its
sub-word tokenizer already shares pieces across inflections, but cleaning still adds about 5 points.</p>""")
    add("<h2>9.4 E3 — Retrieval configurations: fusion and reranking depth</h2>")
    add("<p><b>Objective.</b> Find which multi-stage configuration works best and whether the cross-encoder is worth its cost. "
        "<b>Setup.</b> Test set; best single model vs RRF of BM25 + e5, RRF of all three, and the three-way fusion reranked at depth 20, "
        "50 and 100. Stage-2 time is seconds per question on the T4 (0 for fusion-only rows).</p>")
    e3 = E3.copy(); e3.index = ["e5-large alone", "RRF: BM25 + e5", "RRF: BM25 + e5 + GATE", "RRF + rerank top 20", "RRF + rerank top 50", "RRF + rerank top 100"]
    add(R.table(e3, first="Configuration", caption="E3 fusion and reranking (test set)."))
    add(R.img("fig3_e3.png", "E3 fusion and reranking (Recall@1 and MRR@10)."))
    add("""<p><b>Interpretation.</b> Fusion alone helps modestly: BM25 + e5 lifts Recall@1 from 0.534 to 0.596. Adding GATE raises Recall@10
(0.876) but lowers Recall@1 (0.559) because a weaker ranker adds noise at the top. <b>The cross-encoder makes the difference</b>:
reranking the top 20 gives Recall@1 0.733, the top 50 gives 0.758 (MRR 0.815). Reranking 100 candidates gives identical scores at about
twice the cost (1.33 vs 0.70 s per question), which confirms the depth fixed in advance.</p>""")
    add('<h2>9.5 E4 — Passage granularity: 120-word vs 60-word passages</h2>')
    add("<p><b>Objective.</b> Test whether shorter passages make retrieval more precise. <b>Setup.</b> The same pages cut into 13,377 "
        "passages of about 60 words; relevance judged at page level. BM25 and e5-large at both sizes.</p>")
    add(R.table(E4, first="Configuration (page-level)", caption="E4 passage size (test set, page-level relevance)."))
    add("""<p><b>Interpretation.</b> Shorter passages do not help. BM25 is worse on every metric with 60-word passages (Recall@1 0.565 →
0.516, MRR 0.641 → 0.599): a shorter passage holds fewer of the question's terms. e5 is essentially unchanged (MRR 0.696 vs 0.700).
Since 60-word passages double the index and give the answer model less context, <b>120 words remains the better unit</b>.</p>""")
    add("<h2>9.6 E5 — Retrieval-augmented answering and abstention (RQ3)</h2>")
    add("<p><b>Objective.</b> Measure answer quality, citation accuracy and abstention, and how much retrieval quality matters. "
        "<b>Setup.</b> All 210 test questions with Qwen2.5-3B-Instruct and prompt v1: closed-book (G0); RAG with the top 5 BM25 passages; "
        "RAG with the top 3 or top 5 hybrid passages; and RAG-Hybrid k = 5 with the dev-tuned score threshold.</p>")
    e5 = E5.copy(); e5.columns = [c.replace("abstain_", "abstain ").replace("false_abstention_rate", "false abstention") for c in e5.columns]
    add(R.table(e5, first="Configuration", caption="E5 answering and abstention (test set, Milestone 2)."))
    add(R.img("fig4_e5.png", "E5 answer quality and abstention on the test set."))
    add("""<p><b>Interpretation.</b> Retrieval is what makes answering work. Closed-book, the model reaches F1 0.064, refuses 22 % of
answerable questions and still answers 39 % of the unanswerable ones with invented content. With BM25 passages F1 rises to 0.203;
with hybrid passages to 0.259 (k = 5), so <b>better retrieval translates directly into better answers</b>. Abstention improves too:
RAG-Hybrid k = 5 declines 96 % of unanswerable questions (abstention F1 0.913) while wrongly declining only 4.3 % of answerable ones,
against 14.3 % with BM25 passages. The dev-tuned threshold <b>over-abstains on test</b> (false abstention 0.161): 21 unanswerable dev
questions are too few to calibrate it, so the final system relies on the model's own abstention. Exact match is near zero because the
model answers in sentences; §12 shows that 23 of the 99 flagged answers are correct but penalised by word-overlap metrics.</p>""")

    # ------------------------------------------------------------ 10 final system
    add('<h1>10. The final system (E6–E8)</h1>')
    add("""<p>Milestone 2's error analysis (§12) found that generation, not retrieval, was the main bottleneck: in 82 of 99 failures a
supporting passage was among the five given to the model. After Milestone 2 we therefore (1) fixed the answer generator, (2) tested
two retrieval fixes and (3) compared answer models — each step chosen on dev — and then (4) evaluated the final system once on test.
Everything runs through one code path, <code>BayanQA</code> (<code>src/bayan_pipeline.py</code>), used by both the evaluation notebooks
and the demo.</p>""")
    add("<h2>10.1 Answer generator v2.1</h2>")
    add(f"""<ul>
<li><b>Answer-then-cite prompt.</b> Six Arabic rules: write the answer first in one or two sentences and put the passage number at the
end; never write passage numbers alone; give every item for list questions; Arabic only (a name may be copied as it appears in the
passage); no outside information; otherwise only the abstention sentence. One worked example written by us (a training course
lasting {ar('خمسة أيام [2]')}), not taken from the evaluation set.</li>
<li><b>Blocking Chinese, Japanese and Korean while decoding.</b> The tokenizer vocabulary is scanned once for tokens that write these
scripts (UTF-8 lead bytes 0xE3–0xED; Arabic is untouched) and they are suppressed during generation.</li>
<li><b>One repair pass.</b> An output with no answer text (only citation markers), with Chinese characters, or with English words that
are not in the passages (v2.1 also catches a single word or Latin letters glued to an Arabic word) is regenerated once with a stricter
note. Citation-only output is <i>not</i> turned into an abstention: on the Milestone 2 answers that would have raised false abstention
from 4.3 % to 10.6 %.</li>
<li><b>Refusal parsing.</b> A free-form refusal without a citation (e.g. {ar('لم يتم ذكر ...')}) counts as an abstention.</li>
<li><b>Printed page numbers</b> in citations (§3.4) and <b>numeral-aware scoring</b> for evaluation (§8).</li>
</ul>""")
    BAx = BA.copy()
    def rowsel(names, labels, cols):
        t = BAx.loc[names, cols].copy(); t.index = labels; return t
    cols = ["F1", "F1 (numeral-aware)", "answer recall", "citation accuracy", "abstention F1", "false abstention",
            "citation-only / empty", "Chinese/CJK", "mostly English"]
    fmtc = lambda v: (f"{int(v)}" if float(v).is_integer() and v >= 1 or v == 0 and False else f"{v:.3f}")
    def fmtmix(v):
        return f"{v:.3f}" if isinstance(v, float) and not float(v).is_integer() else (f"{int(v)}" if v == int(v) and v > 1 else f"{v:.3f}")
    add('<h2>10.2 E6 — Effect of the generator fixes (same model)</h2>')
    add("<p><b>Objective.</b> Measure what the generator fixes change with the answer model held fixed. <b>Setup.</b> Qwen2.5-3B-Instruct, "
        "M5 retrieval, k = 5, the 210 test questions: Milestone 2's saved answers (prompt v1) against the final generator (v2.1).</p>")
    e6 = rowsel([M2C, F3B], ["Milestone 2 · Qwen2.5-3B · prompt v1", "Qwen2.5-3B · generator v2.1"], cols)
    e6.columns = ["F1", "F1 (num.)", "ans. recall", "citation acc.", "abst. F1", "false abst.", "citation-only", "Chinese", "English"]
    add(R.table(e6, first="Configuration", fmt=lambda v: f"{int(v)}" if float(v).is_integer() else f"{v:.3f}",
                caption="E6 generator fixes with the same answer model (test set). Last three columns: problem outputs of 210.", wrap="comp"))
    m2r, f3r = BA.loc[M2C], BA.loc[F3B]
    add(f"""<p><b>Interpretation.</b> The fixes remove the format and language failures: problem outputs fall from
{int(m2r[['citation-only / empty', 'Chinese/CJK', 'mostly English']].sum())} to {int(f3r[['citation-only / empty', 'Chinese/CJK', 'mostly English']].sum())},
and the two left are single English words the 3B model kept after the repair pass. Answer recall rises from {m2r['answer recall']:.3f} to
{f3r['answer recall']:.3f} and citation accuracy from {m2r['citation accuracy']:.3f} to {f3r['citation accuracy']:.3f}, because the model now
writes the answer before citing. Token F1, however, falls ({m2r['F1']:.3f} → {f3r['F1']:.3f}): the answers became full sentences, and F1
penalises the extra words when the reference is short. Abstention is unchanged or slightly better (F1 {m2r['abstention F1']:.3f} →
{f3r['abstention F1']:.3f}, false abstention {m2r['false abstention']:.3f} in both).</p>""")

    add('<h2>10.3 E7 — Retrieval fixes, checked on dev</h2>')
    add("""<p><b>Objective.</b> Milestone 2 found 16 test failures caused by retrieval, 7 of them multi-passage questions whose top 5 held
pages about only one part. Two fixes were tested. <b>Question splitting:</b> the answer model splits a multi-part question into two or
three sub-questions, each is retrieved with M5, and the rankings are fused with RRF. <b>Per-page cap:</b> at most two passages from the
same page near the top, so the five passages cover more pages. <b>Setup.</b> Dev only (69 answerable questions; the test questions
were not loaded), notebook <code>05_Retrieval_Fixes</code>. <b>Decision rule, fixed before the results:</b> a fix is adopted only if
Full-Recall@5 improves and Recall@5 does not fall.</p>""")
    rf = RFIX[["Recall@1", "Recall@5", "Full-Recall@5", "MRR@10", "nDCG@10"]].copy()
    add(R.table(rf, first="Setting (dev)", bold_max=list(rf.columns), caption="E7 retrieval fixes on the 69 answerable dev questions."))
    mp = RFIXT.loc["multi_passage"]
    add(f"""<p><b>Interpretation.</b> Neither fix qualified, so <b>M5 stays unchanged</b>. Splitting does what it was meant to for
multi-passage questions (Recall@5 {mp[('M5 (Milestone 2)', 'Recall@5')]:.3f} → {mp[('M5 + question splitting', 'Recall@5')]:.3f}), but the
model split 47 of the 90 dev questions, including 11 simple factoid questions, often into unhelpful pieces — e.g.
{ar('لأي جهات يقترح عقد لقاء دوري عربي…؟')} became {ar('للجهات ما هي؟')} — and Recall@1 fell from {RFIX.loc['M5 (Milestone 2)', 'Recall@1']:.3f}
to {RFIX.loc['M5 + question splitting', 'Recall@1']:.3f}. The cap removed a second passage from the same page that was sometimes the
evidence. With Recall@5 already {RFIX.loc['M5 (Milestone 2)', 'Recall@5']:.3f} on dev, retrieval leaves little to gain: the answer model
remained the place to improve.</p>""")

    add("<h2>10.4 E8 — Choosing the answer model on dev</h2>")
    add("""<p><b>Objective.</b> Testing the demo showed answer errors where the evidence was retrieved: the model declined, reversed a
comparison, or slipped into English. <b>Setup.</b> Notebook <code>06_Model_Comparison</code>: the 90 dev questions, everything fixed
except the answer model (M5, k = 5, generator v2.1): the current Qwen2.5-7B-Instruct; Qwen3.5-9B and Qwen3.5-4B (a newer generation of
the same family; thinking mode off, vision encoder not loaded); and ALLaM-7B-Instruct, a model trained for Arabic. <b>Decision rule,
fixed before the results:</b> a candidate replaces Qwen2.5-7B only if answer recall is at least 0.03 higher, abstention F1 at most 0.03
lower and false abstention at most 0.03 higher, F1 at most 0.02 lower, no problem outputs, at most 15 s per question, and it fits on
the GPU together with the retrieval models.</p>""")
    mc = MC[["answer recall (num)", "F1 (num)", "citation accuracy", "abstention F1", "false abstention", "problem outputs", "one_question_s", "peak_gpu_gb"]].copy()
    mc.columns = ["ans. recall", "F1", "citation acc.", "abst. F1", "false abst.", "problem outputs", "s / question", "peak GPU GB"]
    add(R.table(mc, first="Answer model (dev)", fmt=lambda v: f"{int(v)}" if float(v).is_integer() and v >= 1 or v == 0 else (f"{v:.1f}" if v > 1 else f"{v:.3f}"),
                caption="E8 answer models on the dev set (generator v2.1, M5 retrieval, k = 5). Time and memory on an L4, retrieval models in CPU memory.", wrap="comp"))
    add(R.img("fig6_models_dev.png", "E8 answer models on the dev set."))
    chk = MCC.replace({True: "✓", False: "✗"})
    add(R.table(chk, first="Candidate", caption="E8 decision rule, condition by condition.", cls="num checks"))
    a, b = MC.loc["Qwen3.5-4B"], MC.loc["Qwen2.5-7B-Instruct"]
    add(f"""<p><b>Interpretation.</b> Only <b>Qwen3.5-4B</b> met every condition, so it became the final answer model: answer recall
{a['answer recall (num)']:.3f} vs {b['answer recall (num)']:.3f}, abstention F1 {a['abstention F1']:.3f} vs {b['abstention F1']:.3f}, false
abstention {a['false abstention']:.3f} vs {b['false abstention']:.3f}, {a['one_question_s']:.1f} s per question and {a['peak_gpu_gb']:.1f} GB —
half the size of the model it replaces. Qwen3.5-9B declined {MC.loc['Qwen3.5-9B', 'false abstention']:.3f} of answerable questions.
ALLaM-7B never declined an unanswerable question (abstention F1 {MC.loc['ALLaM-7B-Instruct-preview', 'abstention F1']:.3f}), cited poorly
(citation accuracy {MC.loc['ALLaM-7B-Instruct-preview', 'citation accuracy']:.3f}) and invented an answer for a question about a system the
documents describe but not its encryption. On GPUs under 20 GB (a T4) the demo falls back to Qwen2.5-3B, which Milestone 2 ran on a T4.</p>""")

    add('<h2>10.5 Final evaluation on the test set</h2>')
    add("""<p>Notebook <code>04_Final_Evaluation</code> (one L4 session) first re-scored the saved Milestone 2 answers and checked every
number against the Milestone 2 report, then re-ran retrieval (identical to Milestone 2 to three decimals: M5 Recall@1 0.758, MRR@10
0.815), ran the generator on dev (no problem outputs left for the final model) and finally ran the 210 test questions once with three
answer models: Qwen2.5-3B (the generator fixes alone), Qwen2.5-7B and Qwen3.5-4B (the final system).</p>""")
    fr, mr = BA.loc[FINAL], BA.loc[M2C]
    add(f"""<div class="kpis"><div class="kpi"><b>{fr['answer recall']:.3f}</b><span>answer recall (Milestone 2: {mr['answer recall']:.3f})</span></div>
<div class="kpi"><b>{fr['citation accuracy']:.3f}</b><span>citation accuracy ({mr['citation accuracy']:.3f})</span></div>
<div class="kpi"><b>{fr['abstention F1']:.3f}</b><span>abstention F1 ({mr['abstention F1']:.3f})</span></div>
<div class="kpi"><b>{int(fr[['citation-only / empty', 'Chinese/CJK', 'mostly English']].sum())}</b><span>problem outputs of 210 ({int(mr[['citation-only / empty', 'Chinese/CJK', 'mostly English']].sum())})</span></div></div>""")
    ba = BA[cols].copy()
    ba.index = ["Milestone 2 · Qwen2.5-3B · v1", "Final · Qwen2.5-3B · v2.1", "Final · Qwen2.5-7B · v2.1", "Final · Qwen3.5-4B · v2.1 (final system)"]
    ba.columns = ["F1", "F1 (num.)", "ans. recall", "citation acc.", "abst. F1", "false abst.", "citation-only", "Chinese", "English"]
    add(R.table(ba, first="Configuration (M5, k = 5)", fmt=lambda v: f"{int(v)}" if float(v).is_integer() else f"{v:.3f}",
                caption="Final evaluation on the 210 test questions. Last three columns: problem outputs.", wrap="comp"))
    add(R.img("fig7_final.png", "Final evaluation on the test set (F1 and answer recall numeral-aware)."))
    bt = BYTYPE[[M2C, F3B, F7B, FINAL]].copy(); bt.columns = ["Milestone 2", "Final 3B", "Final 7B", "Final 4B (final)"]
    add(R.table(bt, first="Question type", bold_rowmax=True, caption="Numeral-aware F1 by question type (answerable test questions); best per type in bold."))
    a4 = answers("Qwen3.5-4B"); aa = a4[a4.answerable]
    correct = int((aa.answer_recall >= 0.5).sum()); fa = aa[aa.abstained]
    F = pd.read_csv(f"{REPO}/results/milestone2/failures_test.csv", dtype={"question_id": str})
    miss = set(F[F.failure == "retrieval miss"].question_id)
    fa_miss = len(set(fa.question_id) & miss)
    R.final_correct, R.final_fa = correct, len(fa)
    add(f"""<p><b>Interpretation.</b> The three rows isolate the steps. <b>The generator fixes</b> (same 3B model) remove the broken outputs
and raise answer recall and citation accuracy but cost F1 (§10.2). <b>A larger model of the same family</b> (7B) adds about 7 points of
recall and 8 of citation accuracy. <b>The newer Qwen3.5-4B</b> improves every quality measure again and is the first configuration to
beat Milestone 2 on F1 as well ({fr['F1']:.3f} vs {mr['F1']:.3f}), with no problem outputs. By the 0.5 answer-recall rule it answers
{correct} of the 161 answerable questions correctly, against 64 in Milestone 2. False abstention is {fr['false abstention']:.3f} against
{mr['false abstention']:.3f} ({len(fa)} declined answerable questions instead of 7), but for {fa_miss} of these {len(fa)} the supporting passage
was not among the five retrieved, so declining was the correct behaviour given the evidence. By question type, list
(+{BYTYPE.loc['list', FINAL] - BYTYPE.loc['list', M2C]:.3f}), explanation and numeric questions gain most; factoid F1 is lower than in Milestone 2 because short references are now compared with
full-sentence answers, although factoid answer recall is higher.</p>""")

    # ------------------------------------------------------------ 11 comparison
    add('<h1>11. Comparative analysis and best model</h1>')
    add("<p>Every configuration on the same 210-question test set (retrieval columns: 161 answerable questions; answering rows use M5 "
        "passages unless stated; “—” = does not apply or not measured).</p>")
    rows = []
    for name in ["M1 BM25 (baseline)", "M2 TF-IDF", "M3 multilingual-e5-large", "M4 GATE-AraBert-v1", "M5 Hybrid + reranker"]:
        r = E1.loc[name]
        rows.append([name, r["Recall@1"], r["Recall@5"], r["MRR@10"], r["nDCG@10"]] + [np.nan] * 6)
    m2map = {"G0 closed-book": "G0 closed-book (Qwen2.5-3B)", "RAG-BM25 k=5": "RAG-BM25 k=5 (M2)", "RAG-Hybrid k=3": "RAG-Hybrid k=3 (M2)",
             "RAG-Hybrid k=5": "RAG-Hybrid k=5 (M2)", "RAG-Hybrid k=5 + threshold": "RAG-Hybrid k=5 + threshold (M2)"}
    for k, lab in m2map.items():
        r = M2NUM.loc[k]
        prob = int(BA.loc[M2C, ["citation-only / empty", "Chinese/CJK", "mostly English"]].sum()) if k == "RAG-Hybrid k=5" else np.nan
        rows.append([lab] + [np.nan] * 4 + [r["F1"], r["answer recall"], r["citation accuracy"], r["abstention F1"], r["false abstention"], prob])
    for k, lab in [(F3B, "Final · Qwen2.5-3B · v2.1"), (F7B, "Final · Qwen2.5-7B · v2.1"), (FINAL, "Final · Qwen3.5-4B · v2.1")]:
        r = BA.loc[k]
        rows.append([lab] + [np.nan] * 4 + [r["F1"], r["answer recall"], r["citation accuracy"], r["abstention F1"], r["false abstention"],
                                            int(r[["citation-only / empty", "Chinese/CJK", "mostly English"]].sum())])
    comp = pd.DataFrame(rows, columns=["Configuration", "R@1", "R@5", "MRR@10", "nDCG@10", "F1", "ans. recall", "citation acc.",
                                        "abst. F1", "false abst.", "problem outputs"]).set_index("Configuration")
    h = R.table(comp, first="Configuration", fmt=lambda v: "—" if pd.isna(v) else (f"{int(v)}" if float(v).is_integer() and v != 0 or (v == 0 and False) else f"{v:.3f}"),
                caption="Comparison of all configurations on the test set. Retrieval rows: M1–M5. Answering rows: Milestone 2 (M2) and final generator.", wrap="comp")
    h = h.replace("<tr><td>Final · Qwen3.5-4B · v2.1</td>", '<tr class="hl"><td>Final · Qwen3.5-4B · v2.1</td>').replace(
        "<tr><td>M5 Hybrid + reranker</td>", '<tr class="hl"><td>M5 Hybrid + reranker</td>')
    add(h)
    add(f"""<div class="box"><p><b>Best retriever: M5 (hybrid fusion + cross-encoder reranker).</b> Best on every retrieval metric — Recall@1
0.758, Recall@5 0.894, Recall@10 0.925, MRR@10 0.815, nDCG@10 0.805 — 22 points of Recall@1 above the best single model, for about
0.7 s per question on a T4. Its gain holds for every publisher and question type (E1), and the dev check of two further fixes (E7)
found nothing better.</p>
<p><b>Best answering system: M5 + retrieval-augmented answering with k = 5, generator v2.1 and Qwen3.5-4B</b> — the final system. It is
best on F1 ({fr['F1']:.3f}), answer recall ({fr['answer recall']:.3f}), citation accuracy ({fr['citation accuracy']:.3f}) and abstention F1
({fr['abstention F1']:.3f}), with no citation-only, Chinese or English outputs, and runs on a single Colab L4 at about 3 s per question.</p></div>""")
    add("""<p><b>Why the differences arise.</b> Lexical models depend on shared word forms, so they are sensitive to preprocessing (E2) and fail
on paraphrase; dense models handle paraphrase but blur exact facts such as numbers and names; fusion combines the two, and the
cross-encoder resolves the remaining ranking errors by reading question and passage together (E3). For answering, the quality of the
passages controls both correctness and the decision to abstain (E5). Once retrieval is strong, the answer model's ability to follow
the output format and to pick the right sentence among five similar passages decides the result: the prompt and decoding fixes
remove format and language errors (E6), and a stronger, newer model reads the evidence better (E8, §10.5).</p>""")

    # ------------------------------------------------------------ 12 error analysis
    add('<h1>12. Error analysis</h1>')
    add("""<p><b>Method.</b> In Milestone 2 a test question was flagged as a failure of the best configuration then (RAG-Hybrid k = 5,
Qwen2.5-3B, prompt v1) when no supporting passage was in its top 5 (17), the answer contained less than half of the reference answer's
words (76), it abstained on an answerable question (4), or it answered an unanswerable one (2) — <b>99 failures</b>. All 99 were read
against the reference, the model output and the retrieved pages, and each was given one category, a likely cause and a fix
(<code>data/eval/error_analysis_v1.csv</code>). §12.4 re-checks all 99 against the final system.</p>""")
    counts = ERR.category.value_counts()
    stage = {"C": "Retrieval", "G": "Evaluation"}
    rows = []
    for c in sorted(CAT):
        name, fix = CAT[c]
        rows.append(f"<tr><td class='k'>{c}</td><td><b>{esc(name)}</b></td><td>{stage.get(c, 'Generation')}</td><td style='text-align:right'>{counts.get(c, 0)}</td><td>{esc(fix)}</td></tr>")
    add('<table><thead><tr><th>#</th><th style="width:27%">Category</th><th>Stage</th><th>Count</th><th>Suggested improvement (Milestone 2)</th></tr></thead><tbody>' +
        "".join(rows) + "</tbody></table>" + R.caption("Error categories of the 99 Milestone 2 test failures."))
    add(R.img("fig5_errors.png", "Milestone 2 failures by category."))
    pick = ["Q0009", "Q0018", "Q0095", "Q0006", "Q0094", "Q0171", "Q0017", "Q0049", "Q0079", "Q0033", "Q0001", "Q0040",
            "Q0191", "Q0218", "Q0039", "Q0050", "Q0137", "Q0213", "Q0197", "Q0021", "Q0204", "Q0206", "Q0208", "Q0252"]
    E = ERR.set_index("question_id")
    add('<h2>12.1 Failure cases: expected and actual output</h2>')
    add("<p>24 of the 99 cases, at least two from each category, as output by the Milestone 2 system (long outputs shortened with …).</p>")
    rows = []
    for q in pick:
        r = E.loc[q]
        rows.append(f"<tr><td><b>{q}</b><br>{r.category} · {esc(r.question_type)}</td><td class='ar' dir='rtl'>{esc(clip(r.question, 110))}</td>"
                    f"<td class='ar' dir='rtl'>{esc(clip(r.expected_answer, 90))}</td><td class='ar' dir='rtl'>{esc(clip(r.actual_output))}</td>"
                    f"<td>{esc(r.likely_cause)}</td></tr>")
    add('<table class="cases"><thead><tr><th style="width:8%">Case</th><th style="width:20%">Question</th><th style="width:15%">Expected</th>'
        '<th style="width:22%">Actual output</th><th>Likely cause</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>" +
        R.caption("24 failure cases of the Milestone 2 system."))
    add('<h2>12.2 Frequent error patterns</h2>')
    add("""<ul>
<li><b>Generation, not retrieval, was the main bottleneck.</b> In 82 of the 99 failures a supporting passage <i>was</i> in the top 5.
The largest groups are answers taken from a distractor passage or sentence (D, 17), off-target or unsupported content (F, 10), outputs
that contain only citation markers such as <code>[1]</code> (A, 9) and drift into English or Chinese (B, 9).</li>
<li><b>Extraction damage still matters.</b> 6 of the 9 citation-only outputs come from passages where the answer is a number or a
Latin-script word that PDF extraction placed out of order; one false abstention (Q0206, a fee range) has the same cause.</li>
<li><b>Retrieval misses concentrate on multi-passage questions</b> (7 of the 16 in category C) and on long WHO manuals with many
similar pages; generic wording (Q0079, “a health application”) retrieves the wrong topic. In Q0033 the labelled page was missed but the
same definition was retrieved from another page: an incomplete label rather than a system error.</li>
<li><b>The word-overlap metric under-counts correct answers</b> (G, 23): paraphrases, digits versus number words and extra context push
correct answers below the 0.5 answer-recall line.</li>
<li><b>Abstention errors were rare</b>: 5 false abstentions and 2 unanswerable questions answered — one a bare <code>[1]</code>, one an
invented version number.</li></ul>""")
    add("<h2>12.3 Effect on overall performance</h2>")
    add("""<p>Retrieval misses cap the system: for 17 of the 161 answerable test questions (10.6 %) the answer model never sees the evidence,
and this did not change in the final system (E7). In Milestone 2, generation errors (A, B, D, E, F: 53 cases) affected a third of the
answerable questions and were the largest loss — which is why the work after Milestone 2 targeted the generator and the answer model.
Category G means the automatic scores are pessimistic; numeral-aware scoring recovers only the number-word cases.</p>""")
    add('<h2>12.4 What the final system resolved</h2>')
    add("""<p>The 99 cases were re-checked automatically against the final system's answers: categories A and B count as resolved when the
output has no format or language problem, H when the system now answers, I when it now abstains, and C–G when the answer reaches the
0.5 answer-recall line.</p>""")
    add(R.img("fig8_recheck.png", "The 99 Milestone 2 failures and how many the final system resolves, by category."))
    fc = FCAT.copy(); fc = fc.set_index("category")
    fc.columns = ["Category", "Milestone 2 failures", "resolved · Qwen2.5-3B v2.1", "resolved · final system", "now correct"]
    fc.loc["all", "Category"] = "All"
    add(R.table(fc, first="#", fmt=lambda v: f"{int(v)}", cls="num lead2", caption="Milestone 2 failures resolved by the final generator (same 3B model) and by the final system."))
    ex = [("Q0009", "A"), ("Q0094", "B"), ("Q0191", "D"), ("Q0218", "D"), ("Q0046", "C"), ("Q0022", "E"), ("Q0166", "F")]
    rows = []
    for q, c in ex:
        r = RECHECK.loc[q]
        rows.append(f"<tr><td><b>{q}</b><br>{c}</td><td class='ar' dir='rtl'>{esc(clip(r.expected, 90))}</td>"
                    f"<td class='ar' dir='rtl'>{esc(clip(r.m2_answer, 120))}</td><td class='ar' dir='rtl'>{esc(clip(r.final_answer, 150))}</td>"
                    f"<td>{'resolved' if r.fixed else 'not resolved'}<br>recall {r.final_recall:.2f}</td></tr>")
    add('<table class="cases"><thead><tr><th style="width:7%">Case</th><th style="width:19%">Expected</th><th style="width:25%">Milestone 2 output</th>'
        '<th style="width:36%">Final system output</th><th>Result</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>" +
        R.caption("Milestone 2 failures and the final system's answers."))
    nfix = int(FCAT.loc[FCAT.category == "all", [c for c in FCAT.columns if c.startswith("fixed (Qwen3.5")][0]].iloc[0])
    ncor = int(FCAT.loc[FCAT.category == "all", "correct_now"].iloc[0])
    add(f"""<p><b>Interpretation.</b> The final system resolves {nfix} of the 99 failures and answers {ncor} of them correctly. All format and
language failures (A, B) are gone; wrong-evidence answers (D) drop from 17 to 6 — Q0191 now takes the Berne Convention's date from the
right passage. Retrieval misses (C) are untouched, as expected. Several unresolved cases are correct answers still scored below 0.5:
Q0166's final answer restates the reference almost word for word but with extra context (recall 0.36), which is why a human-judged
sample remains the next step for evaluation.</p>""")
    a4 = answers("Qwen3.5-4B"); aa, uu = a4[a4.answerable], a4[~a4.answerable]
    F = pd.read_csv(f"{REPO}/results/milestone2/failures_test.csv", dtype={"question_id": str})
    miss = set(F[F.failure == "retrieval miss"].question_id)
    wrong = set(aa.question_id[(aa.answer_recall < 0.5) & ~aa.abstained]) - miss
    fab = set(aa.question_id[aa.abstained]) - miss
    ua = int((~uu.abstained).sum())
    total = len(miss) + len(wrong) + len(fab) + ua
    add("<h2>12.5 Failures of the final system</h2>")
    t = pd.DataFrame({"Milestone 2": [17, 76, 4, 2, 99], "Final system": [len(miss), len(wrong), len(fab), ua, total]},
                     index=["Retrieval miss (no supporting passage in the top 5)", "Wrong or incomplete answer (answer recall < 0.5)",
                            "False abstention (evidence retrieved)", "Answered an unanswerable question", "All failures"])
    add(R.table(t, first="Failure type (same rule as Milestone 2)", fmt=lambda v: f"{int(v)}", caption="Test failures by type, Milestone 2 and final system."))
    add(f"""<p>By the same rule the final system has <b>{total} failures instead of 99</b>. What remains: the {len(miss)} retrieval misses; incomplete
answers to list and multi-part questions (E) and answers that mix the evidence with a neighbouring sentence; correct answers penalised
by the word-overlap metric (G); and no answered unanswerable question. Next improvements: sub-question retrieval used only for
multi-passage questions (E7 showed that splitting every question hurts), extract-then-answer for list questions, repair of reversed
digit runs in the text layer, and a semantic or human-judged answer score.</p>""")

    # ------------------------------------------------------------ 13 demo
    add('<h1>13. Running demo</h1>')
    add("""<p>Bayan runs as a web application on a Google Colab GPU and is opened from any browser — the presentation laptop, a phone —
through an ngrok link. The laptop runs nothing locally. Notebook <code>notebooks/03_Bayan_Demo.ipynb</code> starts everything with
<i>Run all</i>.</p>""")
    svg = """<svg viewBox="0 0 680 262" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:SS3,sans-serif">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#5d6675"/></marker></defs>
<rect x="6" y="92" width="112" height="78" rx="6" fill="#f4f7fb" stroke="#1f5fad"/>
<text x="62" y="118" text-anchor="middle" font-size="10" font-weight="700" fill="#1f5fad">Browser</text>
<text x="62" y="134" text-anchor="middle" font-size="8.5" fill="#1d2330">laptop or phone</text>
<text x="62" y="148" text-anchor="middle" font-size="8.5" fill="#1d2330">nothing installed</text>
<line x1="118" y1="131" x2="166" y2="131" stroke="#5d6675" stroke-width="1.3" marker-end="url(#ar)" marker-start="url(#ar)"/>
<text x="142" y="122" text-anchor="middle" font-size="7.5" fill="#5d6675">ngrok</text>
<text x="142" y="145" text-anchor="middle" font-size="7.5" fill="#5d6675">HTTPS</text>
<rect x="168" y="6" width="380" height="250" rx="8" fill="#ffffff" stroke="#b8893f" stroke-dasharray="4 3"/>
<text x="178" y="22" font-size="8.5" font-weight="700" fill="#b8893f">Google Colab GPU runtime (L4) · 03_Bayan_Demo.ipynb · code cloned from GitHub</text>
<rect x="180" y="34" width="160" height="86" rx="6" fill="#f4f7fb" stroke="#1f5fad"/>
<text x="260" y="52" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1f5fad">Streamlit app (:8501)</text>
<text x="260" y="68" text-anchor="middle" font-size="8" fill="#1d2330">right-to-left Arabic page</text>
<text x="260" y="81" text-anchor="middle" font-size="8" fill="#1d2330">question · settings · answer card</text>
<text x="260" y="94" text-anchor="middle" font-size="8" fill="#1d2330">citations · cited page image</text>
<text x="260" y="107" text-anchor="middle" font-size="8" fill="#1d2330">retrieved passages</text>
<line x1="340" y1="77" x2="384" y2="77" stroke="#5d6675" stroke-width="1.3" marker-end="url(#ar)" marker-start="url(#ar)"/>
<text x="362" y="70" text-anchor="middle" font-size="7.5" fill="#5d6675">JSON</text>
<rect x="386" y="34" width="150" height="86" rx="6" fill="#f4f7fb" stroke="#1f5fad"/>
<text x="461" y="52" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1f5fad">Model server (:8000)</text>
<text x="461" y="68" text-anchor="middle" font-size="8" fill="#1d2330">FastAPI · models loaded once</text>
<text x="461" y="81" text-anchor="middle" font-size="8" fill="#1d2330">/ask · /page · /health</text>
<text x="461" y="94" text-anchor="middle" font-size="8" fill="#1d2330">one question at a time</text>
<text x="461" y="107" text-anchor="middle" font-size="8" fill="#1d2330">cached mode without a GPU</text>
<line x1="461" y1="120" x2="461" y2="140" stroke="#5d6675" stroke-width="1.3" marker-end="url(#ar)"/>
<rect x="180" y="142" width="356" height="104" rx="6" fill="#eef6f3" stroke="#2c7a6e"/>
<text x="358" y="159" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c7a6e">BayanQA pipeline (src/bayan_pipeline.py)</text>
<g font-size="8" fill="#1d2330">
<rect x="190" y="168" width="98" height="30" rx="4" fill="#fff" stroke="#2c7a6e"/><text x="239" y="181" text-anchor="middle">BM25 · e5 · GATE</text><text x="239" y="192" text-anchor="middle">top 100 each</text>
<rect x="302" y="168" width="70" height="30" rx="4" fill="#fff" stroke="#2c7a6e"/><text x="337" y="181" text-anchor="middle">RRF (k = 20)</text><text x="337" y="192" text-anchor="middle">fused list</text>
<rect x="386" y="168" width="138" height="30" rx="4" fill="#fff" stroke="#2c7a6e"/><text x="455" y="181" text-anchor="middle">bge reranker (top 50)</text><text x="455" y="192" text-anchor="middle">→ 5 passages</text>
<rect x="190" y="208" width="182" height="30" rx="4" fill="#fff" stroke="#2c7a6e"/><text x="281" y="221" text-anchor="middle">Qwen3.5-4B · prompt v2.1</text><text x="281" y="232" text-anchor="middle">CJK blocked · repair pass</text>
<rect x="386" y="208" width="138" height="30" rx="4" fill="#fff" stroke="#2c7a6e"/><text x="455" y="221" text-anchor="middle">answer + [n] citations</text><text x="455" y="232" text-anchor="middle">→ title, printed page</text>
</g>
<line x1="288" y1="183" x2="300" y2="183" stroke="#2c7a6e" stroke-width="1.2" marker-end="url(#ar)"/>
<line x1="372" y1="183" x2="384" y2="183" stroke="#2c7a6e" stroke-width="1.2" marker-end="url(#ar)"/>
<path d="M455 198 L455 203 L281 203 L281 206" fill="none" stroke="#2c7a6e" stroke-width="1.2" marker-end="url(#ar)"/>
<line x1="372" y1="223" x2="384" y2="223" stroke="#2c7a6e" stroke-width="1.2" marker-end="url(#ar)"/>
<line x1="536" y1="160" x2="568" y2="160" stroke="#5d6675" stroke-width="1.3" marker-end="url(#ar)" marker-start="url(#ar)"/>
<rect x="570" y="34" width="104" height="212" rx="6" fill="#fbf6ec" stroke="#b8893f"/>
<text x="622" y="52" text-anchor="middle" font-size="9.5" font-weight="700" fill="#b8893f">Google Drive</text>
<text x="622" y="65" text-anchor="middle" font-size="8.5" font-weight="700" fill="#b8893f">bayan_cache/</text>
<g font-size="8" fill="#1d2330" text-anchor="middle">
<text x="622" y="86">model weights</text><text x="622" y="102">passage embeddings</text><text x="622" y="118">BM25 index</text>
<text x="622" y="134">retrieval results</text><text x="622" y="150">answers (by question,</text><text x="622" y="162">settings, model,</text><text x="622" y="174">prompt version)</text>
<text x="622" y="194">cited page images</text><text x="622" y="210">Python packages</text><text x="622" y="230" fill="#5d6675">same answer on any</text><text x="622" y="241" fill="#5d6675">device and session</text></g>
</svg>"""
    add(R.raw_figure(svg, "Demo architecture. The browser talks to the Streamlit page through ngrok; the page asks the model server, "
                     "which runs the same <code>BayanQA</code> pipeline as the evaluation; everything slow to rebuild is cached on Google Drive."))
    add("""<h2>13.1 What the demo shows</h2><ul>
<li>A question box with prepared example questions (dev questions of each type, an unanswerable one, open questions) and free input.</li>
<li>An <b>answer card</b> in Arabic with numbered citations; each citation names the document and its <b>printed page number</b> (§3.4).</li>
<li>Tabs with the <b>image of the cited PDF page</b> (rendered with PyMuPDF; rendering only, the text still comes from pypdf), the five
<b>retrieved passages</b> with scores (cited ones highlighted) and the technical details (model, prompt version, timings, raw output).</li>
<li>Settings: hybrid or BM25 retrieval, k = 3 or 5, a side-by-side <b>comparison with the BM25 baseline</b>, and “fresh answer” to bypass
the cache. An unanswerable question returns the fixed abstention sentence.</li></ul>""")
    shots = [("demo_answer.png", "The demo answering a question: Arabic answer with a citation to the document and printed page."),
             ("demo_page.png", "The cited page image and the retrieved passages for the same question.")]
    for f, cap in shots:
        if os.path.exists(f"{SP}/fig/{f}"):
            add(R.img(f, cap, "shot"))
        else:
            add(R.raw_figure('<div class="pending">Screenshot from the rehearsal run on Colab (to be added)</div>', cap))
    add("""<h2>13.2 Caching and consistency</h2>
<p>Everything slow to rebuild or meant to stay the same is cached on Google Drive (<code>src/bayan_cache.py</code>): model weights
(copied to the runtime's disk at start-up, several files at a time), passage embeddings, the BM25 index, retrieval results, answers and
page images. An answer is cached under the normalised question, retriever, k, answer model, prompt version and retrieval version, so the
same question with the same settings returns the <b>identical answer</b> in every session and on every device, and changing the prompt or
model gives a fresh answer rather than a stale one. The final evaluation writes to the same cache, so a test question asked in the demo
returns exactly the evaluated answer.</p>""")
    add("""<h2>13.3 How to run it</h2><ol>
<li>Once: create a free ngrok account and add its authtoken to Colab <i>Secrets</i> as <code>NGROK_TOKEN</code> (with notebook access).</li>
<li>Open <code>03_Bayan_Demo</code> in Colab, choose a GPU runtime (L4 recommended), <i>Run all</i>, and allow Google Drive access.</li>
<li>The notebook mounts Drive, updates the code from GitHub, installs packages from the Drive wheel cache, starts the model server and
prints its progress, answers the prepared questions once (cached), starts Streamlit and prints the ngrok link.</li>
<li>Open the link on the laptop or a phone (on ngrok's free plan, click <i>Visit Site</i> once).</li></ol>
<p><b>Speed.</b> With the models cached on Drive the system was ready in about 2.5–6 minutes in our L4 sessions (153–357 s); Qwen3.5-4B
answers a new question in about 3 s (2.8 s measured in E8) and a cached question instantly. <b>Fallbacks.</b> On a T4 the server
loads Qwen2.5-3B and still shows the final model's answer for any cached question; without a GPU the app opens in <i>cached mode</i>
(cached questions answer normally, new ones show the BM25 passages); if ngrok fails, the notebook prints Colab's own link, which works
in the same browser.</p>""")

    # ------------------------------------------------------------ 14 conclusions
    add('<h1>14. Conclusions and limitations</h1>')
    add(f"""<ul>
<li><b>RQ1 — representation.</b> Multilingual dense embeddings beat lexical models on paraphrased questions, BM25 stays competitive at
rank 1, and fusion with a cross-encoder reranker (M5) is clearly best (Recall@1 0.758, MRR@10 0.815). An Arabic-only sentence-similarity
model is a poor retriever.</li>
<li><b>RQ2 — preprocessing.</b> Normalisation, stop-word removal and light stemming raise BM25 Recall@1 by 75 % relative; dense models need
much less cleaning but still gain about 5 points.</li>
<li><b>RQ3 — abstention.</b> Retrieval turns a model that answers 39 % of unanswerable questions into one that declines 96 % of them; a
dev-tuned score threshold did not transfer to test, and the model's own abstention, given good passages, is the better control. The
final system declines unanswerable questions with abstention F1 {fr['abstention F1']:.3f} and answers no unanswerable test question.</li>
<li><b>Where the gains came from.</b> Once retrieval was strong, the answer side decided quality: an answer-then-cite prompt, blocked
CJK tokens and a repair pass removed every format and language failure, and a newer 4B model chosen on dev raised answer recall from
{mr['answer recall']:.3f} to {fr['answer recall']:.3f} and citation accuracy from {mr['citation accuracy']:.3f} to {fr['citation accuracy']:.3f}
over Milestone 2 — while using half the memory of the 7B model.</li>
</ul>
<h2>Limitations</h2><ul>
<li>The evaluation set was drafted and checked by AI models, not by people; a human-judged sample of answers is still missing.</li>
<li>Word-overlap answer metrics under-count correct paraphrases (category G); exact match is near zero for sentence answers.</li>
<li>The dev set is small (90 questions): one question moves a dev metric by about 1.4 points, so dev decisions carry noise.</li>
<li>17 answerable test questions are never answerable because their evidence is not retrieved; multi-passage questions remain hardest.</li>
<li>Extraction can move numbers and bold phrases within a line; the text is not repaired, and some answers inherit the disorder.</li>
<li>The corpus is 79 % WHO; the demo needs a GPU runtime for new questions.</li></ul>""")

    # ------------------------------------------------------------ 15 contributions
    add("<h1>15. Team contributions</h1>")
    add("""<table><thead><tr><th style="width:22%">Member</th><th>Milestone 1</th><th>Milestone 2</th><th>Final system and demo</th></tr></thead><tbody>
<tr><td>Ahmed ElKhateeb (23-101063)</td><td>Problem definition, dataset screening, exploratory data analysis</td><td>Evaluation-set intake and review, experiment design (E1, E3, E5), Colab runs, error analysis</td><td>Final Colab runs (E6–E8, final evaluation), demo testing that found the answer and page-number problems, model selection</td></tr>
<tr><td>Ahmed Sherif (23-101272)</td><td>Preprocessing pipeline, documentation</td><td>Processed passage views for E2 and E4, metric definitions, documentation and report</td><td><span style="background:#fff3cd">[to be confirmed by the team]</span></td></tr>
</tbody></table>
<p class="note">Use of AI tools: the evaluation set was drafted by GPT-6 (Codex) and checked by Claude, as described in §6.1; code and the
reports were prepared with the help of an AI assistant (Claude). Every number reported comes from the executed notebooks.</p>""")

    # ------------------------------------------------------------ 16 references
    add('<h1>16. References</h1>')
    add("<h2>Course documents and dataset</h2>")
    refs = ["Natural Language Processing Course — Project Description; Milestone 1: Data Preprocessing Pipeline; Milestone 2: Model Development, Experimental Evaluation, and Error Analysis. Egypt University of Informatics, Dr. Mona Abdelazim, 2026.",
            f'Bayan team. Bayan corpus v1, evaluation set v1, code and notebooks. <a href="{CODE}">{CODE}</a>, 2026.']
    add("<ol style='margin-left:14pt;font-size:8.6pt'>" + "".join(f"<li>{r}</li>" for r in refs) + "</ol>")
    add("<h2>Source documents (corpus v1, downloaded 2 and 4 November 2026)</h2>")
    m = MANIFEST[MANIFEST.screening_status == "ACCEPT"].copy()
    rows = "".join(f"<tr><td>{esc(r.document_id)}</td><td>{esc(str(r.title))}</td><td>{esc(str(r.licence))}</td><td style='text-align:right'>{int(r.passages)}</td>"
                   f"<td style='font-size:7pt;word-break:break-all'>{esc(str(r.source_url))}</td></tr>" for r in m.itertuples())
    add('<table class="cases"><thead><tr><th style="width:20%">Document</th><th style="width:32%">Title</th><th>Licence</th><th>Passages</th><th style="width:26%">URL</th></tr></thead><tbody>' +
        rows + "</tbody></table>" + R.caption("The 24 corpus documents (from the manifest; the 16 rejected PDFs and their reasons are listed there too)."))
    add("<h2>Papers, models and software</h2>")
    refs = [
        "Robertson, S., &amp; Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. <i>Foundations and Trends in Information Retrieval</i>, 3(4).",
        "Lù, X. H. (2024). BM25S: Orders of magnitude faster lexical search via eager sparse scoring. arXiv:2407.03618.",
        "Wang, L., et al. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672 — <code>intfloat/multilingual-e5-large</code>.",
        "Nacar, O., et al. (2025). GATE: General Arabic Text Embedding with Matryoshka representation learning and hybrid loss training. arXiv:2505.24581 — <code>Omartificial-Intelligence-Space/GATE-AraBert-v1</code>.",
        "Chen, J., et al. (2024). BGE M3-Embedding. arXiv:2402.03216 — reranker <code>BAAI/bge-reranker-v2-m3</code>.",
        "Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. <i>SIGIR</i>.",
        "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115 — <code>Qwen/Qwen2.5-3B-Instruct</code>, <code>Qwen/Qwen2.5-7B-Instruct</code>.",
        "Qwen Team (2026). Qwen3.5 model cards — <code>Qwen/Qwen3.5-4B</code> (final answer model), <code>Qwen/Qwen3.5-9B</code>. https://huggingface.co/Qwen/Qwen3.5-4B",
        "Bari, M. S., et al. (2024). ALLaM: Large language models for Arabic and English. arXiv:2407.15390 — <code>humain-ai/ALLaM-7B-Instruct-preview</code>.",
        "Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. <i>NeurIPS</i>.",
        "Rajpurkar, P., et al. (2016). SQuAD: 100,000+ questions for machine comprehension of text. <i>EMNLP</i>. Mozannar, H., et al. (2019). Neural Arabic question answering (ARCD). <i>WANLP</i>.",
        "Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT. <i>EMNLP</i> (sentence-transformers). Wolf, T., et al. (2020). Transformers. <i>EMNLP: System Demonstrations</i>.",
        "Pedregosa, F., et al. (2011). Scikit-learn. <i>JMLR</i>, 12. Bird, S., et al. (2009). NLTK (Arabic stop words). Abainia, K., et al. (2017). A novel robust Arabic light stemmer (ARLSTem). <i>JETAI</i>, 29(3).",
        "pypdf 6.21.2 (text extraction); PyMuPDF 1.28.2 (extractor comparison and page rendering); wordfreq 3.1.1 (Speer); Unicode Standard Annex #15 (NFKC).",
        "Paszke, A., et al. (2019). PyTorch. <i>NeurIPS</i>. Streamlit (web app); FastAPI and Uvicorn (model server); ngrok and pyngrok (public link); Google Colab and Google Drive; pandas, NumPy, Matplotlib.",
        "Creative Commons. CC BY 3.0 IGO, CC BY-SA 3.0 IGO and CC BY-NC-SA 3.0 IGO licences. WHO IRIS DSpace REST API (listing WHO publications).",
    ]
    add("<ol start='3' style='margin-left:14pt;font-size:8.6pt'>" + "".join(f"<li>{r}</li>" for r in refs) + "</ol>")
