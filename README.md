# Bayan (بيان) — Arabic PDF Question Answering

Bayan answers Arabic questions from a fixed collection of 24 Arabic PDF documents (WHO, UNESCO, WIPO, ITU). It retrieves the relevant passages, writes a short Arabic answer, cites the document and printed page number it used, and declines when the documents do not contain the answer. Text comes **only from the PDFs' embedded text layer — no OCR, no vision models**.

Final project for the Natural Language Processing course, Egypt University of Informatics (instructor: Dr. Mona Abdelazim).

**Report:** [`docs/Bayan_Final_Report.pdf`](docs/Bayan_Final_Report.pdf) covers the whole project: dataset, EDA, preprocessing, experiments E1–E8, the final system, error analysis and the demo. The two milestone reports as submitted are in [`docs/`](docs/).

**Video:** [`docs/Bayan_project_showcase.mp4`](docs/Bayan_project_showcase.mp4) (12 min: the presentation, then the demo). [Download it directly](https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa/raw/main/docs/Bayan_project_showcase.mp4) if it doesn't play on the page.

**Short film:** [`docs/Bayan_Case_of_the_Missing_Answer.mp4`](docs/Bayan_Case_of_the_Missing_Answer.mp4) (2:38: how Bayan works, told as a detective story, with an AI voice). [Download it directly](https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa/raw/main/docs/Bayan_Case_of_the_Missing_Answer.mp4).

**Slides:** [`docs/Bayan_Presentation.pptx`](docs/Bayan_Presentation.pptx), with the script in the speaker notes.

## Results

All numbers are for the 210 held-out test questions (161 answerable, 49 unanswerable), which were never used for tuning.

| System (retrieval M5, k = 5 passages) | F1 | Answer recall | Citation accuracy | Abstention F1 | False abstention | Broken outputs¹ |
|---|---|---|---|---|---|---|
| Milestone 2 · Qwen2.5-3B · prompt v1 | 0.259 | 0.383 | 0.638 | 0.913 | 0.043 | 27 |
| Final generator · Qwen2.5-3B · v2.1 | 0.214 | 0.473 | 0.712 | 0.923 | 0.043 | 2 |
| Final generator · Qwen2.5-7B · v2.1 | 0.253 | 0.546 | 0.796 | 0.916 | 0.056 | 1 |
| **Final system · Qwen3.5-4B · v2.1** | **0.289** | **0.618** | **0.830** | **0.925** | 0.050 | **0** |

¹ Answers that were only citation markers, drifted into Chinese, or used English words.

- **Retrieval (M5):** BM25 + multilingual-e5-large + GATE-AraBert-v1 fused with reciprocal-rank fusion, then reranked by bge-reranker-v2-m3. Recall@1 0.758, Recall@5 0.894 and MRR@10 0.815, against 0.522, 0.689 and 0.594 for BM25 alone.
- **Answer model:** Qwen3.5-4B was chosen on the dev split from Qwen2.5-7B, Qwen3.5-9B, Qwen3.5-4B and ALLaM-7B. It answers 104 of the 161 answerable test questions correctly, against 64 for Milestone 2. Answers take about 2.8 s per question on an L4.

![Final evaluation on the test set](docs/build/fig/fig7_final.png)

## Notebooks

| # | Notebook | What it does | Runtime |
|---|---|---|---|
| 1 | [`Bayan_Milestone1`](notebooks/Bayan_Milestone1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/Bayan_Milestone1.ipynb) | Corpus check (SHA-256), text extraction, passages, EDA, the 10-step preprocessing pipeline | CPU, about 5 min |
| 2 | [`Milestone2_Notebook`](notebooks/Milestone2_Notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/Milestone2_Notebook.ipynb) | Experiments E1–E5: representations, preprocessing, fusion and reranking, passage size, RAG and abstention | GPU (T4) |
| 3 | [`03_Bayan_Demo`](notebooks/03_Bayan_Demo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/03_Bayan_Demo.ipynb) | **The running demo**: starts the Streamlit app and prints a public ngrok link | GPU (L4 recommended) |
| 4 | [`04_Final_Evaluation`](notebooks/04_Final_Evaluation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/04_Final_Evaluation.ipynb) | Reproduces the Milestone 2 numbers, then evaluates the final system on the test split (E6) | GPU (L4) |
| 5 | [`05_Retrieval_Fixes`](notebooks/05_Retrieval_Fixes.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/05_Retrieval_Fixes.ipynb) | E7: question splitting and a per-page cap, tested on dev (neither adopted) | GPU |
| 6 | [`06_Model_Comparison`](notebooks/06_Model_Comparison.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/06_Model_Comparison.ipynb) | E8: four answer models compared on dev; chooses Qwen3.5-4B | GPU (L4) |

To follow the experiments in order, run 1 → 2 → 5 → 6 → 4. Notebook 3 is the demo. Each notebook has a jupytext `.py` twin with the same code.

## Run the demo

The demo runs on Google Colab, and any computer with a browser can open it.

1. **Once:** create a free [ngrok](https://ngrok.com) account, copy its authtoken, and add it in Colab under *Secrets* (the key icon) with the name `NGROK_TOKEN`. Turn on notebook access for it.
2. Open [`03_Bayan_Demo`](https://colab.research.google.com/github/AhmedElkhateeb11/bayan-arabic-pdf-qa/blob/main/notebooks/03_Bayan_Demo.ipynb) and choose a GPU runtime (*Runtime → Change runtime type*; an L4 is recommended).
3. Click *Run all* and allow access to Google Drive.
4. The notebook prints the ngrok link. Open it on a laptop or phone, and click *Visit Site* once on ngrok's free-plan notice.

The first run downloads the models from Hugging Face into `MyDrive/bayan_cache/`. Later runs copy them from Drive and are ready in about 2.5–6 minutes.

Every answer is cached on Drive, keyed by the question, retriever, k, model, prompt version and retrieval setting. Asking the same question again returns the identical answer, including the exact answers from the final evaluation.

**Fallbacks**
- On a T4 (under 20 GB), the app uses Qwen2.5-3B for new questions and still shows the final model's cached answers.
- Without a GPU, the app runs in *cached mode*: cached questions answer normally, and new ones show the BM25 passages.
- If ngrok fails, the notebook prints Colab's own port link, which works in the same browser.

To run it locally instead, use a CUDA GPU. Qwen3.5-4B is used on GPUs with at least 20 GB, and Qwen2.5-3B on smaller ones (set `BAYAN_LLM` to override). The cache is kept in `cache/` inside the repository, or in the folder that `BAYAN_CACHE` names. Then run:

```bash
pip install -r requirements.txt
uvicorn bayan_server:app --app-dir app --host 127.0.0.1 --port 8000 &
streamlit run app/bayan_app.py
```

## Repository layout

```
data/corpus_v1/
  pdf/                      the 24 accepted PDFs (licences in DATA_LICENSES.md)
  manifest_v1.csv           all 40 screened PDFs: source URL, licence, SHA-256, counts, decision and reason
  passages_v1.jsonl         6,729 passages of ~120 words: passage_id, file, pdf_page, words, text
  page_scores_v1.jsonl      page-level screening measures for all 6,033 screened pages
  page_labels_v1.csv        PDF page → printed page number, used in citations
data/eval/                  evaluation set v1 (300 questions), dev/test split, Milestone 2 error analysis
src/
  bayan_preprocess.py       extraction, passages and the preprocessing pipeline (Milestone 1)
  bayan_retrieval.py        BM25, TF-IDF, dense retrievers, RRF fusion, cross-encoder reranker
  bayan_rag.py              answer generator v2.1: prompt, CJK token blocking, repair pass, refusal parsing
  bayan_eval.py             retrieval and answer metrics, numeral-aware scoring
  bayan_pipeline.py         BayanQA: the single code path used by the demo and the final evaluation
  bayan_cache.py            Google Drive cache for models, indexes, embeddings and answers
  bayan_pages.py            printed page labels
app/                        FastAPI model server, Streamlit app, demo questions
notebooks/                  the six notebooks above (+ .py sources)
results/milestone2/         Milestone 2 answers and failure list
results/final/              final answers (dev and test, three models), comparison tables, run info
scripts/                    corpus screening and evaluation-set scripts
docs/                       final report, videos, presentation, Milestone 1 and 2 reports, report builder (docs/build/)
```

`passage_id` = `<document_id>_p<pdf page, 4 digits>_<chunk index>`, e.g. `who_10665_383109_p0060_0`. Passage IDs and PDF page numbers are frozen, because the evaluation set refers to them.

## Team

| Member | ID |
|---|---|
| Ahmed ElKhateeb | 23-101063 |
| Ahmed Sherif | 23-101272 |

Who did what is in §15 of the final report.

## Licences

- **Code:** MIT ([LICENSE](LICENSE)).
- **Documents:** each PDF and the text derived from it keeps its publisher's licence (CC BY, CC BY-SA or CC BY-NC-SA 3.0 IGO). See [DATA_LICENSES.md](DATA_LICENSES.md).
- **Models:** the models are downloaded from Hugging Face under their own licences and are not redistributed here.
- **Report fonts:** SIL Open Font License 1.1 ([`docs/build/fonts/`](docs/build/fonts/)).
