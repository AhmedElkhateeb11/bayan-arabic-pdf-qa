"""Cover and chapters 1–8: requirements, problem, dataset, EDA, preprocessing, evaluation set, models, metrics."""
from report_common import *


def build(R: Report):
    add = R.add
    # ------------------------------------------------------------ cover
    add(f"""<section class="cover">
<div class="kicker">Natural Language Processing Course · Final Project Report</div>
<div class="title">Bayan: Arabic PDF Question Answering Using NLP and Retrieval-Augmented Generation</div>
<div class="artitle">بيان — الإجابة عن الأسئلة من وثائق PDF العربية</div>
<div class="sub">Final report: problem definition, dataset and preprocessing, text representations and models, experiments,
comparative and error analysis, the final system and its running demo</div>
<table class="info"><tbody>
<tr><td>University</td><td>Egypt University of Informatics</td></tr>
<tr><td>Course</td><td>Natural Language Processing Course</td></tr>
<tr><td>Instructor</td><td>Dr. Mona Abdelazim</td></tr>
<tr><td>Team</td><td>Ahmed ElKhateeb (23-101063)<br>Ahmed Sherif (23-101272)</td></tr>
<tr><td>GitHub repository</td><td><a href="{CODE}">github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa</a></td></tr>
<tr><td>Notebooks (Colab)</td><td><a href="{COLAB}Bayan_Milestone1.ipynb">Bayan_Milestone1</a> · <a href="{COLAB}Milestone2_Notebook.ipynb">Milestone2_Notebook</a>
· <a href="{COLAB}03_Bayan_Demo.ipynb">03_Bayan_Demo</a> · <a href="{COLAB}04_Final_Evaluation.ipynb">04_Final_Evaluation</a>
· <a href="{COLAB}05_Retrieval_Fixes.ipynb">05_Retrieval_Fixes</a> · <a href="{COLAB}06_Model_Comparison.ipynb">06_Model_Comparison</a></td></tr>
<tr><td>Earlier reports</td><td><code>docs/Bayan_Milestone1_Report.pdf</code>, <code>docs/Bayan_Milestone2_Report.pdf</code> (as submitted)</td></tr>
</tbody></table>
<div class="toc">Contents: 1 Requirements and deliverables · 2 Problem definition · 3 Dataset · 4 Exploratory data analysis ·
5 Preprocessing pipeline · 6 Evaluation set and protocol · 7 Text representations and models · 8 Evaluation metrics ·
9 Experiments E1–E5 · 10 The final system (E6–E8) · 11 Comparative analysis and best model · 12 Error analysis ·
13 Running demo · 14 Conclusions and limitations · 15 Team contributions · 16 References</div>
</section>""")

    # ------------------------------------------------------------ 1 requirements
    def req(rows):
        out = ['<table><thead><tr><th style="width:30%">Requirement (project description)</th><th>How it is met</th>'
               '<th style="width:10%">Where</th><th style="width:4%"></th></tr></thead><tbody>']
        for r in rows:
            if len(r) == 1:
                out.append(f'<tr class="sec"><td colspan="4">{r[0]}</td></tr>')
            else:
                out.append(f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td class='ok'>✓</td></tr>")
        return "".join(out) + "</tbody></table>"

    add('<h1 class="page">1. Project requirements and deliverables</h1>')
    add("<p>This report combines the Milestone 1 report (problem, dataset, analysis and preprocessing) and the Milestone 2 "
        "report (models, experiments, comparison and error analysis) with the work done after Milestone 2: fixes to the "
        "answer generator, two dev-set studies, the final evaluation and the running demo. The table maps every requirement "
        "and deliverable of the project description to this report (§) and the repository. All numbers come from the outputs "
        "of the executed notebooks saved in the repository.</p>")
    add(req([
        ["Project requirements"],
        ["1. Problem definition: one real-world problem, ≥ 3 objectives, ≥ 1 research question",
         "Arabic question answering over official PDFs with page citations and abstention; 4 objectives; 3 research questions", "§2"],
        ["2. Dataset: ≥ 5,000 text instances; source, attributes, labels and collection documented",
         "6,729 passages from 24 Arabic PDFs (WHO, UNESCO, WIPO, ITU); manifest, fields, screening; 300-question labelled evaluation set", "§3, §6"],
        ["3. Exploratory data analysis: ≥ 4 analyses", "Five analyses: overview, data quality, text length, Arabic-specific features, task-specific analysis", "§4"],
        ["4. Text preprocessing: ≥ 4 operations", "Ten operations in three text views, each justified by the analysis", "§5"],
        ["5. Text representation: ≥ 4 techniques, ≥ 2 traditional and ≥ 2 embedding-based",
         "TF-IDF and BM25; multilingual-e5-large and GATE-AraBert-v1; plus a hybrid of them", "§7, E1"],
        ["6. Model development: ≥ 3 models, a baseline and ≥ 1 advanced approach",
         "Five retrievers (baseline BM25 … hybrid + cross-encoder), closed-book and retrieval-augmented answering, five answer LLMs compared", "§7, §10"],
        ["7. Experimental evaluation: ≥ 4 experiments", "Eight: E1–E5 (representation, preprocessing, retrieval configuration, passage size, answering) and E6–E8 (generator fixes, retrieval fixes, answer model)", "§9, §10"],
        ["8. Performance metrics: ≥ 4", "Recall@k, MRR@10, nDCG@10, P@5, Full-Recall; exact match, token F1, answer recall, citation accuracy, abstention precision/recall/F1", "§8"],
        ["9. Comparative analysis: one table covering all models; best approach identified", "One table of every configuration on the same test set; best retriever and best answering system justified", "§11"],
        ["10. Error analysis: ≥ 20 failure cases, categorised", "All 99 Milestone 2 test failures in nine categories, 24 shown in full; re-checked against the final system", "§12"],
        ["Project deliverables"],
        ["1. Detailed problem definition", "Problem, motivation, objectives, users, research questions, task", "§2"],
        ["2. Dataset preparation pipeline", "Screening, extraction and passage building; <code>scripts/</code>, <code>notebooks/Bayan_Milestone1.ipynb</code>", "§3–§5"],
        ["3. NLP pipeline", "<code>src/</code>: preprocessing, retrieval, answering, pipeline (<code>BayanQA</code>), cache, page numbers", "§5, §7, §10"],
        ["4. Models evaluation", "<code>Milestone2_Notebook</code> (E1–E5), <code>04_Final_Evaluation</code>, <code>05_Retrieval_Fixes</code>, <code>06_Model_Comparison</code>", "§9–§12"],
        ["5. Running demo", "Streamlit web app on a Colab GPU, opened from any browser through an ngrok link (<code>03_Bayan_Demo</code>)", "§13"],
        ["6. GitHub repository", f'<a href="{CODE}">{CODE.replace("https://", "")}</a> — code, data, notebooks with outputs, results, reports', "README"],
        ["7. Final project presentation", "Presented at the discussion, with the running demo (§13)", "—"],
    ]))

    # ------------------------------------------------------------ 2 problem
    add('<h1 class="page">2. Problem definition</h1>')
    add(f"""<p><b>Title.</b> Bayan ({ar('بيان')}): Arabic PDF Question Answering Using NLP and Retrieval-Augmented Generation.</p>
<h2>2.1 Problem statement and motivation</h2>
<p>Arabic-speaking professionals rely on long official PDF guidance — WHO health manuals, UNESCO education reports, WIPO business
guides — that often runs to hundreds of pages. Finding one answer means reading or keyword-searching the whole document, and
general-purpose chatbots answer fluently but without evidence and sometimes incorrectly. Bayan answers an Arabic question from a
fixed collection of Arabic PDFs, cites the document and page it used, and declines when the documents do not contain the answer.</p>
<p>Arabic PDFs are hard to process even when they are born digital: the embedded text layer can contain presentation-form code
points, Persian look-alike letters, glued words, detached diacritics, leaked font glyph names and running headers mixed into the
body text. As agreed with the instructor, the project uses <b>no OCR and no vision models</b>: all text comes from the PDFs'
embedded text layer. The NLP challenge is to make imperfect Arabic text retrievable and answerable without “repairing” it by
guessing.</p>
<h2>2.2 Objectives and how far they were met</h2>
<table><thead><tr><th style="width:52%">Objective</th><th>Result</th><th style="width:7%">Where</th></tr></thead><tbody>
<tr><td>1. Build a reproducible corpus of at least 5,000 Arabic passages with document and page provenance from openly licensed,
born-digital PDFs, with a documented automatic quality screen.</td><td>6,729 passages from 24 PDFs; rebuilt identically from the
PDFs by the Milestone 1 notebook.</td><td>§3</td></tr>
<tr><td>2. Design an Arabic preprocessing pipeline that repairs extraction artefacts without deleting information, with separate
views for reading and matching.</td><td>Ten operations, three views; lexical retrieval Recall@1 +75 % relative (E2).</td><td>§5, E2</td></tr>
<tr><td>3. Compare at least four text representations for passage retrieval with Recall@k, MRR and nDCG.</td><td>Four
representations and a hybrid; the hybrid with a cross-encoder reranker reaches Recall@1 0.758, MRR@10 0.815.</td><td>E1, E3</td></tr>
<tr><td>4. Build a retrieval-augmented answerer that cites document and page and abstains on unsupported questions, evaluated on an
independently written question set.</td><td>Final system: answer recall 0.618, citation accuracy 0.830, abstention F1 0.925 on the
test set; running demo. The question set was written and checked by two AI models, not by people (§6).</td><td>§10, §13</td></tr>
</tbody></table>
<h2>2.3 Target users and application domain</h2>
<p>Arabic-speaking health workers and public-health students, education and digital-inclusion policymakers, and small-business
owners looking for intellectual-property guidance. Domain: public-health and policy guidance published by UN agencies (WHO,
UNESCO, WIPO, ITU) in Modern Standard Arabic.</p>
<h2>2.4 Research questions</h2>
<ul>
<li><b>RQ1.</b> Which text representation (TF-IDF, BM25, multilingual or Arabic sentence embeddings) best retrieves the supporting
passage for an Arabic question over imperfectly extracted PDFs?</li>
<li><b>RQ2.</b> How much do Arabic orthographic normalisation and extraction-artefact repair change retrieval quality, and does the
effect differ between lexical and dense representations?</li>
<li><b>RQ3.</b> Can the system reliably abstain when the corpus does not contain the answer, and what controls the balance between
coverage and wrong answers?</li>
</ul>
<h2>2.5 NLP task</h2>
<p>Closed-corpus question answering with three parts: (a) <b>passage retrieval</b> — rank the 6,729 passages for a question;
(b) <b>grounded answering</b> — generate an Arabic answer from the top passages with a citation to document and page; (c)
<b>answerability</b> — decide whether the retrieved evidence supports an answer at all, and otherwise reply with the fixed sentence
{ar('لا تتوفر في الوثائق معلومات كافية للإجابة عن هذا السؤال')}.</p>""")

    # ------------------------------------------------------------ 3 dataset
    add('<h1>3. Dataset</h1>')
    m = MANIFEST[MANIFEST.screening_status == "ACCEPT"].copy()
    m["pub"] = m.document_id.map(lambda d: "WHO (HQ and EMRO)" if d.startswith("who") else "UNESCO" if d.startswith("unes")
                                 else "WIPO" if d.startswith("wipo") else "ITU")
    g = m.groupby("pub").agg(Documents=("document_id", "size"), **{"PDF pages": ("pdf_pages", "sum")},
                             **{"Kept pages": ("kept_pages", "sum")}, Words=("kept_words", "sum"), Passages=("passages", "sum"))
    g = g.loc[["WHO (HQ and EMRO)", "UNESCO", "WIPO", "ITU"]]
    g.loc["Total"] = g.sum()
    g["Share"] = (g.Passages / g.loc["Total", "Passages"] * 100).round().astype(int).astype(str) + " %"
    tot = g.loc["Total"]
    add(f"""<div class="kpis"><div class="kpi"><b>{int(tot.Documents)}</b><span>accepted documents (40 screened)</span></div>
<div class="kpi"><b>{int(tot['Kept pages']):,}</b><span>kept pages of {int(tot['PDF pages']):,}</span></div>
<div class="kpi"><b>{int(tot.Passages):,}</b><span>passages (dataset instances)</span></div>
<div class="kpi"><b>{int(tot.Words):,}</b><span>words, Modern Standard Arabic</span></div></div>""")
    add("<h2>3.1 How the corpus was built</h2>")
    add("""<ol>
<li><b>Corpus replaced.</b> The project started from Central Bank of Egypt regulation PDFs whose embedded text was corrupted; since
the goal is Arabic NLP rather than banking, we moved to openly licensed Arabic publications whose text layer can be extracted.</li>
<li><b>Extractor chosen by testing.</b> On every candidate we compared pypdf and PyMuPDF. PyMuPDF swapped the lam-alef ligature in
every file tested, damaging 5–31 % of Arabic tokens; pypdf did not. All extraction uses pypdf 6.21.2.</li>
<li><b>Screening rule agreed with the instructor.</b> Dr. Mona Abdelazim confirmed that an instance is a passage, that at least
5,000 are required, and that PDFs with a few damaged words are acceptable. We therefore keep good pages, drop bad ones, and accept
a document if its kept pages average at most 3 % damaged words.</li>
<li><b>Search widened.</b> Through the WHO IRIS repository's public API we listed 935 Arabic WHO publications, downloaded the 26
longest recent ones and screened them with the same rule; together with WIPO, UNESCO and ITU documents, 40 PDFs were screened.</li>
<li><b>Integrity checks.</b> A word-order check (common collocations read forward vs reversed) rejected two documents whose words
were reversed line by line; a pypdf-vs-PyMuPDF word-count check rejected one with text read twice outside the page box and one
where pypdf lost 37 % of the text.</li>
<li><b>Corpus v1 frozen.</b> 24 accepted documents → 2,228 kept pages → 6,729 page-bounded passages, with a manifest of all 40
screened PDFs (URL, licence, SHA-256, counts, decision and reason).</li>
</ol>""")
    add("<h2>3.2 Name, sources and size</h2>")
    add(f"""<table><tbody>
<tr><td style="width:18%"><b>Name</b></td><td>Bayan corpus v1 (Arabic PDF question-answering corpus)</td></tr>
<tr><td><b>Sources</b></td><td>WHO IRIS and WHO EMRO; UNESCO (UNESDOC, UNESCO Beirut, UNESCO/OSCE); WIPO; ITU — official publisher servers (§16)</td></tr>
<tr><td><b>Link</b></td><td><a href="{CODE}">{CODE}</a> — folder <code>data/corpus_v1/</code> (PDFs, manifest, passages, page scores, printed page numbers)</td></tr>
<tr><td><b>Language</b></td><td>Modern Standard Arabic; some English acronyms, reference lists and numbers</td></tr>
<tr><td><b>Licences</b></td><td>CC BY 3.0 IGO (WIPO), CC BY-SA 3.0 IGO (UNESCO), CC BY-NC-SA 3.0 IGO (WHO, ITU); per document in <code>DATA_LICENSES.md</code></td></tr>
</tbody></table>""")
    add(R.table(g, first="Publisher", fmt=lambda v: f"{int(v):,}", caption="Corpus v1 by publisher (from <code>data/corpus_v1/manifest_v1.csv</code>)."))
    add("<h2>3.3 Collection and screening</h2>")
    add("""<p>Born-digital Arabic PDFs were downloaded from the publishers' servers (2 and 4 November 2026). Text was extracted with pypdf
(no OCR) and every page of all 40 PDFs (6,033 pages) was scored automatically:</p>
<div class="box"><p><b>Page kept</b> if it has ≥ 40 Arabic words, ≥ 60 % Arabic letters, ≤ 5 % words unknown to the wordfreq Arabic
lexicon (“damaged words”), ≤ 3 replacement characters (U+FFFD), no swapped lam-alef and no reversed word order.<br>
<b>Document accepted</b> if its kept pages average ≤ 3 % damaged words, common phrases are not reversed, and pypdf reads the same
visible text as PyMuPDF (no hidden, off-page or missing text).</p></div>
<p>24 documents were accepted and 16 rejected: 8 had no usable page (broken font encoding), 4 averaged more than 3 % damaged words,
2 had reversed word order and 2 had hidden or missing text.</p>""")
    lab = PAGES.groupby("document_id").source.first().value_counts()
    add("<h2>3.4 Passages and page numbers</h2>")
    add(f"""<p>Each kept page is split into k = round(words / 120) equal parts (at least one), so every passage is about 120 words and
maps to exactly one citable page. Passage IDs have the form <code>&lt;document_id&gt;_p&lt;page&gt;_&lt;chunk&gt;</code> (e.g.
<code>who_10665_383109_p0060_0</code>) and are frozen, because the evaluation set refers to them.</p>
<p><b>Printed page numbers.</b> <code>pdf_page</code> is the page's position in the file, which is what the evaluation uses. Readers,
however, look for the number printed on the page, which differs when a document has covers and front matter (in the WHO
early-warning guide, file page 151 is printed as 135). <code>data/corpus_v1/page_labels_v1.csv</code> maps every page to its printed
number — from the PDF's own page labels for {lab.get('pdf_label', 0)} documents and from a constant offset found in the page text for
the other {lab.get('text_offset', 0)} (no OCR) — and the demo cites printed page numbers (§13).</p>""")
    add("<h2>3.5 Fields and labels</h2>")
    add("""<table><thead><tr><th style="width:30%">File</th><th>Fields</th></tr></thead><tbody>
<tr><td><code>manifest_v1.csv</code></td><td>document_id, file, publisher, title, source_url, pdf_url, licence, download_date, sha256, pdf_pages, kept_pages, kept_words, passages, damaged_word_rate_kept, reversed_order_ratio, extractor, screening_status, reject_reason</td></tr>
<tr><td><code>passages_v1.jsonl</code></td><td>passage_id, file, pdf_page, words, exact_dup_of, text</td></tr>
<tr><td><code>page_scores_v1.jsonl</code></td><td>file, sha, page, words, ar_tokens, oov, ar_share, lat_share, fffd, swaps, fwd, rev, reversed, keep</td></tr>
<tr><td><code>passages_v1_processed.parquet</code></td><td>passage_id, document_id, pdf_page, publisher, text_v1, clean_text, retrieval_text, tfidf_text, words_clean, sentences, counts per cleaning operation</td></tr>
<tr><td><code>page_labels_v1.csv</code></td><td>document_id, pdf_page, printed_page, source</td></tr>
</tbody></table>
<p><b>Labels.</b> The PDFs contain no questions or answers. The labelled evaluation set of 300 questions (reference answers,
answer spans, supporting passages and pages, question type, answerability) is described in §6.</p>""")

    # ------------------------------------------------------------ 4 EDA
    add('<h1>4. Exploratory data analysis</h1>')
    add("<p>Five analyses were run in the Milestone 1 notebook; all numbers come from its output.</p>")
    add("<h2>4.1 EDA 1 — Dataset overview</h2>")
    add(R.img("m1_eda1.png", "Passages per document, coloured by publisher (24 documents, 6,729 passages).", "half"))
    add("""<p>The corpus exceeds the 5,000-passage requirement by 1,729 passages but is unbalanced: WHO provides 79 % of passages. Results
are therefore also reported per publisher (E1), and evaluation questions were allocated per document by the square root of its size
(7–12 questions per document) rather than in proportion to it.</p>""")
    add("<h2>4.2 EDA 2 — Data quality</h2>")
    add(R.img("m1_eda2.png", "(a) Document screening, (b) page-level outcome in accepted documents, (c) damaged-word rate per accepted document with the 3 % acceptance limit."))
    q = pd.DataFrame({"Count": ["2,790 / 562 / 47", "0", "3", "335 → 297", "4,117 (117 passages)", "2,899 (31 passages)"]},
                     index=["Pages in accepted documents / dropped by the screen / empty", "Empty passages after cleaning (missing values)",
                            "Exact duplicate passages (a repeated back cover)", "Near-duplicate passages (shared boilerplate), before → after cleaning",
                            "Persian look-alike letters (⁨ی⁩ ⁨ھ⁩ ⁨ک⁩)", "Leaked font glyph names (/uni0627, two.fitted)"])
    add(R.table(q, first="Quality measure", caption="Data quality measures."))
    add("""<p>Most rejected PDFs failed completely because their fonts map glyphs to wrong code points. Inside accepted PDFs one page in
five is dropped — mostly covers, figures, tables and reference lists rather than damaged prose. Two problems were invisible to the
screen because its lexicon check counts only Arabic-letter tokens: Persian look-alike letters, which look identical on the page but
never match an Arabic query, and font glyph names leaked from chart labels. Each led to a preprocessing step (§5).</p>""")
    add('<h2>4.3 EDA 3 — Text characteristics</h2>')
    add(R.img("m1_eda3.png", "(a) Words per kept page, (b) words per clean passage, (c) words per passage by publisher."))
    add("""<p>Kept pages average 360 words (median 350, maximum 1,826). Clean passages have a median of 116 words (34–178), 741 characters
and 6 sentences. Splitting pages into ≈ 120-word passages keeps each passage within embedding-model input limits and citable to a
single page while still holding a complete answer; E4 tests the alternative of 60-word passages.</p>""")
    add("<h2>4.4 EDA 4 — Arabic-specific characteristics</h2>")
    a4 = pd.DataFrame({"Count": ["44,885", "126,056", "1.28", "60,072", "32,398 vs 63,666", "151,947 vs 11,962", "75,937 vs 63",
                                 "11,571", "7.4 %", "4"]},
                      index=["Presentation-form characters in raw pypdf output (fixed by NFKC)", "Tatweel (kashida) characters in raw output",
                             "Diacritics per 100 Arabic letters (partial vocalisation)", "Words starting with ⁨آ⁩ / ⁨إ⁩ / ⁨أ⁩",
                             "Word-final ⁨ى⁩ vs ⁨ي⁩", "Word-final ⁨ة⁩ vs ⁨ه⁩", "Western vs Arabic-Indic digits",
                             "Latin-script tokens (acronyms such as WHO, IP, TB)", "Passages with more than 5 % Latin characters",
                             "Colloquial (dialect) marker words"])
    add(R.table(a4, first="Feature", caption="Arabic-specific characteristics of the corpus.", cls="arfeat"))
    add("""<p>The text is formal Modern Standard Arabic: dialect markers are essentially absent. Variation is orthographic and technical —
hamza forms of alef, ⁨ي⁩ / ⁨ى⁩ and ⁨ه⁩ / ⁨ة⁩ at word end, optional diacritics, justification tatweel, presentation forms and Persian look-alike
letters. Because users type these inconsistently, lexical retrieval needs a normalised view. Code-switching is limited to acronyms
and references.</p>""")
    add("<h2>4.5 EDA 5 — Task-specific analysis for retrieval and QA</h2>")
    add(f"""<ul>
<li><b>Topic coverage.</b> The top TF-IDF terms per document are distinct — tuberculosis ({ar('سل')}), tobacco ({ar('تبغ، نيكوتين')}),
nursing ({ar('تمريض')}), emergency alerts ({ar('إنذار')}), patents ({ar('براءة، اختراع')}), ageing ({ar('شيخوخة')}). Several WHO documents
share primary-care and child-health vocabulary, where retrieval errors are most likely — confirmed in E1 and §12.</li>
<li><b>Remaining extraction errors.</b> Because a damaged form is rare, it scores high in TF-IDF and becomes visible: dropped letters,
the lost alef of {ar('بال')}, glued table cells and URL fragments. These are the “few damaged words” accepted by the instructor.</li>
<li><b>Vocabulary.</b> Retrieval view: 790,018 tokens, 52,316 types. TF-IDF view (stop words removed, light-stemmed): 618,762 tokens,
21,399 types.</li>
<li><b>Numbers.</b> 80 % of passages contain a number, so numeric questions are realistic (30 in the evaluation set).</li>
<li><b>Questions and answers.</b> None exist in the sources; the evaluation set is built separately (§6).</li>
</ul>""")

    # ------------------------------------------------------------ 5 preprocessing
    add('<h1>5. Preprocessing pipeline</h1>')
    add("""<p>Every passage gets three views. The <b>clean</b> view is what a reader sees and what answers are generated from; nothing is
removed from it unless it is extraction noise. The <b>retrieval</b> and <b>TF-IDF</b> views are used only for matching. Passage
boundaries were fixed after steps 1–2, so passage IDs never change. Implementation: <code>src/bayan_preprocess.py</code>.</p>""")
    ops = [("1", "Unicode NFKC normalisation", "page", "44,885 presentation-form characters (EDA 4)", "Only compatibility characters change", "44,885"),
           ("2", "Tatweel removal", "page", "≈ 126,000 kashida characters split identical words", "Kashida carries no meaning", "126,056"),
           ("3", "Boilerplate removal (running headers, side tabs, page numbers)", "clean", "Headers repeated on 20–98 % of a document's pages, often glued to body text", "Line must repeat on ≥ 20 % of pages and have ≥ 2 words", "12,929 words · 1,991 passages"),
           ("4", "Glyph-name artefact removal", "clean", "2,899 leaked glyph names in 31 passages (chart labels)", "Pattern matches glyph-name syntax only", "2,899 · 31 passages"),
           ("5", "Letter unification ⁨ی⁩ ⁨ھ⁩ ⁨ک⁩ → ⁨ي⁩ ⁨ه⁩ ⁨ك⁩", "clean", "4,117 Persian look-alike letters (EDA 2)", "Follows the drawn glyph: word-final ⁨ی⁩ → ⁨ى⁩", "4,117 · 117 passages"),
           ("6", "Whitespace and diacritic repair", "clean", "Diacritics detached by extraction", "Only removes a space before a diacritic", "365 · 223 passages"),
           ("7", "Glued-word splitting", "clean", "Words joined at line breaks", "Only tokens unknown to the lexicon; both parts must be frequent words", "821 · 634 passages"),
           ("8", "Orthographic normalisation (diacritics, ⁨ة⁩ → ⁨ه⁩, ⁨ى⁩ → ⁨ي⁩, ⁨أإآ⁩ → ⁨ا⁩, digits, punctuation)", "retrieval", "Spelling variants (EDA 4)", "Clean text keeps original spelling", "all passages"),
           ("9", "Tokenisation, stop-word removal, light stemming (NLTK, ARLSTem)", "TF-IDF", "Vocabulary reduction (EDA 5)", "Never applied to clean or embedding input", "all passages"),
           ("10", "Sentence segmentation", "clean", "Sentence statistics; answer evidence", "Segmentation only", "all passages")]
    add('<table><thead><tr><th>#</th><th style="width:24%">Operation</th><th>View</th><th style="width:25%">Purpose / evidence</th>'
        '<th>Guard against information loss</th><th style="width:13%">Effect on corpus</th></tr></thead><tbody>' +
        "".join(f"<tr><td class='k'>{a}</td><td><b>{esc(b)}</b></td><td>{c}</td><td>{esc(d)}</td><td>{esc(e)}</td><td>{esc(f)}</td></tr>" for a, b, c, d, e, f in ops) +
        "</tbody></table>" + R.caption("Preprocessing operations, their justification and effect."))
    add("""<p>The word count falls from 802,922 to 789,940 (−1.6 %): boilerplate and glyph names removed, partly offset by split words. In
the notebook's audit samples 14 of 15 and 15 of 15 glued-word splits are correct; the one error is a product name split in two.</p>""")
    P = pd.read_parquet(f"{REPO}/data/processed/passages_v1_processed.parquet",
                        columns=["passage_id", "text_v1", "clean_text", "retrieval_text", "tfidf_text"]).set_index("passage_id")
    r = P.loc["wipo_pub_917_1_AR_p0036_0"]
    def cut(s, start, n=150):
        i = max(0, s.find(start)); return clip(s[i:], n)
    rows = [("Page text after steps 1–2", cut(r.text_v1, "كم ت")), ("Clean view (answer model, embeddings, reranker)", cut(r.clean_text, "كم ت")),
            ("Retrieval view (normalised; BM25 in E2)", cut(r.retrieval_text, "كم ت")), ("TF-IDF view (stop words, stemming; BM25, TF-IDF)", cut(r.tfidf_text, "دوم"))]
    add('<h2>5.1 One passage in its views</h2><p>WIPO <i>Inventing the Future</i>, file page 36 (<code>wipo_pub_917_1_AR_p0036_0</code>). '
        'Ta marbuta becomes ha, hamza forms of alef become bare alef and punctuation is removed in the retrieval view; the TF-IDF view '
        'also drops stop words and strips affixes. The number moved within its line by extraction (“24”, “سنة20”) is left as extracted '
        'in every view (§5.2).</p>')
    add('<table class="views"><thead><tr><th style="width:27%">View</th><th>Text</th></tr></thead><tbody>' +
        "".join(f"<tr><td><b>{a}</b></td><td class='ar' dir='rtl'>{esc(b)}</td></tr>" for a, b in rows) + "</tbody></table>" +
        R.caption("The same passage in each view (first words)."))
    add("""<h2>5.2 Operations deliberately not applied to the clean text</h2><ul>
<li><b>Stop-word removal, stemming, digit or punctuation removal.</b> Answers often hinge on function words, numbers and dates;
these run only in the TF-IDF view.</li>
<li><b>Diacritic removal.</b> Diacritics disambiguate words; they are removed only for matching.</li>
<li><b>Re-ordering words</b> where extraction moved a bold phrase or number within a line: no reliable rule exists, and a wrong guess
would corrupt the evidence. §12 shows this residual damage still causes some answer errors.</li>
<li><b>OCR or language-model “repair”.</b> Rewriting would make the evidence differ from the PDF page that is cited.</li></ul>
<p><b>Reproducibility.</b> <code>notebooks/Bayan_Milestone1.ipynb</code> installs pinned versions, clones the repository, verifies all
24 PDFs against their SHA-256, re-extracts 2,790 pages and rebuilds all 6,729 passages identically to the published
<code>passages_v1.jsonl</code>, then runs the analysis and pipeline in about 5 minutes on Colab.</p>""")

    # ------------------------------------------------------------ 6 evaluation set
    add('<h1>6. Evaluation set and protocol</h1>')
    add("""<h2>6.1 The evaluation set</h2>
<p>A labelled question set was needed because the corpus has no native QA labels. 300 Arabic questions were drafted by a separate AI
model (GPT-6 via Codex) from the passages alone, so the people building the retrievers did not write their own test. Each question
has a reference answer, verbatim answer spans, supporting passage IDs and pages, a type and an answerability label. An automatic
validator (<code>scripts/validate_eval.py</code>) checks that every span occurs verbatim in its passage, that IDs and pages exist,
that questions do not copy more than four consecutive words from the passage, and that per-document quotas are met; it reported no
errors.</p>
<p>Every question was then checked against the text of its supporting passages, and the key terms of each unanswerable question were
searched across all 6,729 passages. <b>This check was done by an AI model (Claude)</b>, a different model from the one that drafted the
set, not by the team: 292 questions were accepted, 8 edited (reasons recorded in <code>reviewer_notes</code>) and none rejected.</p>""")
    add(R.table(SPLIT, first="Question type", fmt=lambda v: f"{int(v)}",
                caption="Verified evaluation set by type and split. The 70 unanswerable questions are 35 near-miss (on a corpus topic, but the asked fact is absent) and 35 out-of-corpus."))
    add("""<h2>6.2 Split and leakage control</h2>
<p>The verified set is split once, stratified by type with a fixed seed (2026), into a <b>development set of 90 questions</b> (69
answerable, 21 unanswerable) and a <b>test set of 210 questions</b> (161 answerable, 49 unanswerable). The split is saved in
<code>data/eval/split_v1.csv</code> and every notebook asserts it is unchanged. Every model and configuration in this report is scored
on the <b>same 210 test questions</b>.</p>
<div class="box"><p><b>Every choice was made on dev.</b> BM25 k1 and b, the fusion constant and weights and the abstention threshold
(Milestone 2), the retrieval fixes (E7, rejected) and the answer model (E8, Qwen3.5-4B) were all chosen on the 90 dev questions with
decision rules written down before the results; the reranking depth (50) was fixed in advance. The answer-generator fixes (E6) were
<i>motivated</i> by Milestone 2's test-set error analysis, but they are generic — output format and language, not content — contain
nothing from the evaluation set, and were checked on dev before the single final test run. No model is trained on the corpus or the
questions (all are pretrained), so there is no training data to leak.</p></div>""")

    # ------------------------------------------------------------ 7 models
    add('<h1>7. Text representations and models</h1>')
    add("<p>All retrievers rank the same 6,729 passages: two traditional lexical representations, two pretrained neural embedding "
        "models and one multi-stage pipeline. An instruction-tuned LLM then answers from the retrieved passages.</p>")
    models = [
        ("M1", "BM25 (Okapi)", "Baseline · traditional", "Ranks passages by query-term matches, with term-frequency saturation and length normalisation.", "Standard strong baseline for QA retrieval; fast, no GPU, interpretable."),
        ("M2", "TF-IDF cosine", "Traditional", "Vector-space model: TF-IDF vectors of word uni- and bigrams, cosine similarity.", "Second traditional representation; bigrams capture multi-word terms."),
        ("M3", "multilingual-e5-large", "Embedding · multilingual", "Bi-encoder (XLM-RoBERTa large, 560M parameters, 1,024-d) trained for retrieval; question and passage embedded separately, cosine similarity.", "Strong multilingual retriever; matches paraphrases that share no words."),
        ("M4", "GATE-AraBert-v1", "Embedding · Arabic", "Arabic-only bi-encoder (AraBERT base, 135M, 768-d) trained with Matryoshka and hybrid loss on Arabic NLI/STS.", "Tests whether a language-specific model beats a multilingual one."),
        ("M5", "Hybrid + reranker", "Advanced retrieval", "Top 100 from M1, M3 and M4 fused with reciprocal-rank fusion (RRF); the fused top 50 re-scored by the cross-encoder bge-reranker-v2-m3 (568M), which reads question and passage together.", "Combines exact-term and semantic evidence; cross-encoders are more accurate than bi-encoders for final ranking."),
        ("G0", "Closed-book LLM", "Answering baseline", "The answer model with the question only and the same abstention instruction.", "Shows what retrieval adds and how often the model invents answers."),
        ("G", "Retrieval-augmented answering", "Generative answering", "The top-k passages (k = 3 or 5) are numbered [1]..[k]; the model answers in Arabic only from them, cites the numbers, or writes the fixed abstention sentence. Cited numbers are mapped back to document pages.", "Grounded, verifiable answers are the project's goal."),
        ("", "Answer LLMs", "Instruction-tuned", "Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct (Milestone 2); Qwen3.5-4B, Qwen3.5-9B and ALLaM-7B-Instruct compared in E8; <b>Qwen3.5-4B</b> in the final system.", "Open, reproducible models with Arabic support that run on one Colab GPU."),
    ]
    add('<table><thead><tr><th>ID</th><th>Model</th><th>Type</th><th style="width:38%">Description</th><th>Rationale</th></tr></thead><tbody>' +
        "".join(f"<tr><td class='k'>{a}</td><td><b>{esc(b)}</b></td><td>{esc(c)}</td><td>{d}</td><td>{esc(e)}</td></tr>" for a, b, c, d, e in models) +
        "</tbody></table>" + R.caption("Implemented representations, models and configurations."))
    add("<h2>7.1 Configurations and hyperparameters</h2>")
    hp = [
        ("M1 BM25", "<code>bm25s</code> 0.2.14; input <code>tfidf_text</code>; <b>k1 = 1.2, b = 0.9</b> (grid on dev, §9.1)"),
        ("M2 TF-IDF", "scikit-learn <code>TfidfVectorizer</code>; word n-grams 1–2, sublinear tf, min_df 1, L2 norm; 333,818 features"),
        ("M3 e5-large", "<code>intfloat/multilingual-e5-large</code>; prefixes <code>query:</code> / <code>passage:</code>; max 512 tokens; fp16; normalised embeddings"),
        ("M4 GATE", "<code>Omartificial-Intelligence-Space/GATE-AraBert-v1</code>; mean pooling; max 512 tokens; fp16; cosine"),
        ("M5 Hybrid", "Top 100 from each of M1, M3, M4. RRF score = Σ w<sub>i</sub>/(k + rank<sub>i</sub>) with <b>k = 20, weights (1, 1, 1)</b> (grid on dev). Rerank the fused top <b>50</b> with <code>BAAI/bge-reranker-v2-m3</code>, max 512 tokens"),
        ("Answering (Milestone 2)", "Prompt v1; <code>Qwen/Qwen2.5-3B-Instruct</code> on a T4; bf16; greedy decoding; ≤ 200 new tokens; k = 3 or 5"),
        ("Answering (final)", "Prompt <b>v2.1</b> (§10.1); <b><code>Qwen/Qwen3.5-4B</code></b>, thinking mode off, vision encoder not loaded; Chinese/Japanese/Korean tokens blocked; one repair pass; k = 5 hybrid passages; bf16; greedy; ≤ 200 new tokens. <code>Qwen2.5-3B-Instruct</code> on GPUs under 20 GB"),
        ("Abstention threshold", "Milestone 2 option: abstain when the top reranker score is below <b>τ = 0.293</b> (dev); not used in the final system (E5)"),
        ("Hardware / software", "Google Colab: T4 16 GB (Milestone 2), L4 24 GB (final runs); Python 3.13, PyTorch, transformers 5.24, sentence-transformers; code in <code>src/</code>"),
    ]
    add('<table><thead><tr><th style="width:20%">Component</th><th>Settings</th></tr></thead><tbody>' +
        "".join(f"<tr><td><b>{a}</b></td><td>{b}</td></tr>" for a, b in hp) + "</tbody></table>" + R.caption("Settings."))

    # ------------------------------------------------------------ 8 metrics
    add('<h1>8. Evaluation metrics and why they fit</h1>')
    met = [
        ("Retrieval", "Recall@k (k = 1, 5, 10)", "1 if a supporting passage is in the top k", "The answer model reads only the top k passages; a miss caps answer quality."),
        ("Retrieval", "MRR@10", "Mean of 1 / rank of the first supporting passage", "Rewards putting evidence first, which matters with k = 3–5."),
        ("Retrieval", "nDCG@10", "Rank-discounted gain over all supporting passages", "Handles questions with several relevant passages."),
        ("Retrieval", "P@5, Full-Recall@k", "Share of the top 5 that is relevant; share of a question's supporting passages found in the top k", "Context precision; completeness for multi-passage questions."),
        ("Answer", "Exact match, token F1", "SQuAD-style overlap after Arabic normalisation (diacritics, alef/ya/ta marbuta, article ال)", "Standard QA metrics (SQuAD, ARCD)."),
        ("Answer", "Answer recall", "Share of the reference answer's words found in the generated answer", "The LLM answers in sentences; this checks the answer is in them."),
        ("Answer", "Numeral-aware F1 / recall", "The same after mapping Arabic number words and Eastern Arabic digits to digits (ستة أشهر = 6 أشهر)", "Correct numeric answers were scored 0 (error category G)."),
        ("Answer", "Citation accuracy", "A cited page is a supporting page (answered questions)", "Verifiable page citations are the project's goal."),
        ("Answer", "Abstention P / R / F1, false-abstention rate", "Unanswerable = positive class; false abstention = declined answerable questions", "RQ3: decline unanswerable questions without refusing answerable ones."),
        ("Answer", "Problem outputs", "Citation-only or empty outputs, Chinese/Japanese/Korean text, English words not in the passages", "Usability: such answers are useless to a reader."),
    ]
    add('<table><thead><tr><th>Stage</th><th>Metric</th><th>Definition</th><th>Why it fits</th></tr></thead><tbody>' +
        "".join(f"<tr><td>{a}</td><td><b>{b}</b></td><td>{esc(c)}</td><td>{d}</td></tr>" for a, b, c, d in met) + "</tbody></table>" +
        R.caption("Metrics."))
    add("<p>Retrieval metrics are averaged over the 161 answerable test questions; answer metrics over the answerable questions and "
        "abstention metrics over all 210. Relevance is at passage level, except in E4 where passage boundaries differ and a retrieved "
        "passage counts if it lies on a supporting page. Numeral-aware scores equal the original ones for answers without numbers.</p>")
