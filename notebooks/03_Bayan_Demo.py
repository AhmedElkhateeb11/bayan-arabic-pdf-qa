# %% [markdown]
# # Bayan (بيان) — live demo
#
# Starts the final Bayan system on Colab's GPU and publishes its Streamlit web app through **ngrok**, so any
# device (the presentation laptop, a phone) can open it in a browser.
#
# | Step | What happens | First run | Later runs |
# |---|---|---|---|
# | 1–3 | GPU check, Google Drive, latest code, packages (from the Drive wheel cache) | ~2 min | ~1 min |
# | 4 | Model server: loads BM25, multilingual-e5-large, GATE, the reranker and Qwen2.5 | ~10–20 min (downloads, then saves to Drive) | ~3–5 min (copies from Drive) |
# | 5 | Warm-up: the prepared questions are answered once and cached on Drive | ~3 min | seconds (from the cache) |
# | 6–7 | Streamlit + ngrok link | seconds | seconds |
#
# **Before the first run (once):** in Colab, open 🔑 *Secrets* (left bar) and add `NGROK_AUTHTOKEN` (from
# dashboard.ngrok.com → *Your Authtoken*) and `NGROK_DOMAIN` (dashboard → *Domains*, your free static domain, e.g.
# `something.ngrok-free.app`); switch on *Notebook access* for both. Optional: `HF_TOKEN` (a Hugging Face read token).
#
# **Runtime:** *Runtime → Change runtime type → GPU* (L4 or A100 runs the 7B answer model, T4 the 3B model). Then
# *Runtime → Run all*. Without a GPU the app still opens, in *cached mode*: prepared questions answer from the cache.
#
# Everything slow or meant to stay the same is cached in `MyDrive/bayan_cache` (model weights, passage
# embeddings, the BM25 index, packages, answers, page images), so the same question gives the same answer
# in every session, on every device signed in to the same Google account.

# %% [markdown]
# ## 1. GPU and Google Drive

# %%
import json, os, shutil, subprocess, sys, time

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else ""
print("GPU:", gpu or "none — Bayan will start in cached mode (answers already in the cache only)")

from google.colab import drive
drive.mount("/content/drive")
CACHE = "/content/drive/MyDrive/bayan_cache"
os.makedirs(CACHE, exist_ok=True)
os.environ["BAYAN_CACHE"] = CACHE
print("cache:", CACHE, "| files:", sum(len(f) for _, _, f in os.walk(CACHE)))

# %% [markdown]
# ## 2. Latest code

# %%
REPO = "/content/bayan-arabic-pdf-qa"
URL = "https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa.git"
if os.path.isdir(f"{REPO}/.git"):
    subprocess.run(["git", "-C", REPO, "pull", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", URL, REPO], check=True)
os.chdir(REPO)
print(subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 3. Packages (cached as wheels on Drive) and secrets

# %%
# torch, transformers and sentence-transformers come with Colab; only the extra packages are installed and cached
PKGS = ["bm25s==0.2.14", "streamlit==1.68.0", "pyngrok==9.1.5", "pymupdf==1.28.2", "wordfreq==3.1.1",
        "pypdf==6.21.2", "fastapi==0.168.2", "uvicorn==0.54.0"]
WHEELS = f"{CACHE}/wheels"
os.makedirs(WHEELS, exist_ok=True)
if not any(f.endswith(".whl") for f in os.listdir(WHEELS)):
    print("first run: saving packages to the Drive wheel cache …")
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", WHEELS, *PKGS], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--find-links", WHEELS, *PKGS], check=True)

import nltk
NLTK_DIR = f"{CACHE}/nltk_data"
os.makedirs(NLTK_DIR, exist_ok=True)
os.environ["NLTK_DATA"] = NLTK_DIR
nltk.data.path.insert(0, NLTK_DIR)  # registered first: newer NLTK only downloads into folders on its path
nltk.download("stopwords", download_dir=NLTK_DIR, quiet=True)

from google.colab import userdata
def secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None
NGROK_AUTHTOKEN, NGROK_DOMAIN, HF_TOKEN = secret("NGROK_AUTHTOKEN"), secret("NGROK_DOMAIN"), secret("HF_TOKEN")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
print("ngrok token:", "found" if NGROK_AUTHTOKEN else "MISSING (see the note at the top)",
      "| static domain:", NGROK_DOMAIN or "none (a random address each session)")

# %% [markdown]
# ## 4. Model server
# Loads every model once and keeps it in GPU memory. The first time, weights are downloaded from Hugging Face
# and saved to Drive; afterwards they are copied from Drive. The cell prints progress until Bayan is ready.

# %%
import requests

def server_up():
    try:
        return requests.get("http://127.0.0.1:8000/health", timeout=3).json()
    except Exception:
        return None

if not server_up():
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cpu",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    server_log = open("/content/bayan_server.log", "a")
    subprocess.Popen([sys.executable, "-m", "uvicorn", "bayan_server:app", "--app-dir", "app",
                      "--host", "127.0.0.1", "--port", "8000"], stdout=server_log, stderr=subprocess.STDOUT, env=env)

shown, t0 = 0, time.time()
while True:
    h = server_up()
    if h:
        for line in h["log"][shown:]:
            print(f"[{time.time() - t0:5.0f}s] {line}")
        shown = len(h["log"])
        if h["status"] != "loading":
            break
    time.sleep(5)
if h["status"] == "ready":
    print("\nREADY:", json.dumps(h["info"], ensure_ascii=False))
else:
    print(open("/content/bayan_server.log").read()[-3000:])
    raise RuntimeError("the model server failed to start (log above)")

# %% [markdown]
# ## 5. Warm-up: answer the prepared questions once (cached on Drive)

# %%
EXAMPLES = json.load(open("app/demo_questions.json", encoding="utf-8"))
for ex in EXAMPLES:
    t = time.time()
    r = requests.post("http://127.0.0.1:8000/ask", json={"question": ex["question"], "k": 5, "retriever": "hybrid"},
                      timeout=900).json()
    src = "cache" if r.get("from_cache") else f"{time.time() - t:.0f}s"
    ans = r.get("answer") or "(no answer in cached mode)"
    cites = ", ".join(f"{c['document_id']} p.{c['page']}" for c in r.get("citations", []))
    print(f"{ex['id']:6} [{src:>5}] {ans[:110]}  ← {cites}")

# %% [markdown]
# ## 6. Streamlit app

# %%
def app_up():
    try:
        return requests.get("http://127.0.0.1:8501/_stcore/health", timeout=3).text.strip() == "ok"
    except Exception:
        return False

if not app_up():
    app_log = open("/content/bayan_app.log", "a")
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/bayan_app.py", "--server.port", "8501",
                      "--server.headless", "true"], stdout=app_log, stderr=subprocess.STDOUT,
                     env={**os.environ, "BAYAN_API": "http://127.0.0.1:8000"})
for _ in range(60):
    if app_up():
        break
    time.sleep(1)
print("Streamlit:", "running on port 8501" if app_up() else "NOT running — see /content/bayan_app.log")

# %% [markdown]
# ## 7. Public link (ngrok)
# Open the link on the laptop or a phone. On ngrok's free plan the first visit shows a short ngrok notice;
# click **Visit Site**. If ngrok fails, the Colab link printed below works in this same browser.

# %%
from pyngrok import conf, ngrok
public_url = None
if NGROK_AUTHTOKEN:
    conf.get_default().auth_token = NGROK_AUTHTOKEN
    for t in ngrok.get_tunnels():
        ngrok.disconnect(t.public_url)
    try:
        public_url = ngrok.connect(8501, "http", domain=NGROK_DOMAIN).public_url if NGROK_DOMAIN \
            else ngrok.connect(8501, "http").public_url
    except Exception as e:
        print("ngrok with the static domain failed:", e, "\n→ trying a random address")
        public_url = ngrok.connect(8501, "http").public_url
from google.colab.output import eval_js
colab_url = eval_js("google.colab.kernel.proxyPort(8501)")
print("\n" + "=" * 70)
print("BAYAN IS LIVE:", public_url or "(no ngrok token — use the Colab link)")
print("Colab link (this browser only):", colab_url)
print("=" * 70)

# %% [markdown]
# ## 8. Status (run any time) and stop

# %%
h = server_up()
print("server:", h["status"] if h else "down", "| app:", "up" if app_up() else "down", "| link:", public_url)
if h and h.get("info"):
    print("answers cached on Drive:", h["info"]["cached_answers"], "| model:", h["info"]["answer_model"],
          "| GPU:", h["info"]["gpu"])
print(open("/content/bayan_server.log").read()[-1500:])

# %%
# Stop everything (uncomment to run). Closing the Colab runtime does the same.
# ngrok.kill(); subprocess.run(["pkill", "-f", "streamlit run"]); subprocess.run(["pkill", "-f", "uvicorn bayan_server"])
