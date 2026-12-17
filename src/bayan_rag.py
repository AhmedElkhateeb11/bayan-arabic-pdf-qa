"""Retrieval-augmented answering for Bayan.

The model sees the question and the top-k passages, numbered [1]..[k]. It must answer in Arabic only from
those passages, cite the passage numbers it used, and otherwise reply with the fixed abstention sentence.
Numbered citations are mapped back to "document_id:page" so citation accuracy can be scored.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from bayan_eval import ABSTAIN_TEXT, is_abstention

SYSTEM_RAG = (
    "أنت مساعد يجيب عن الأسئلة باللغة العربية الفصحى اعتمادًا فقط على المقاطع المرقّمة المرفقة من وثائق رسمية. "
    "اكتب إجابة قصيرة ودقيقة (جملة أو جملتان) ثم اذكر رقم المقطع أو المقاطع التي استندت إليها بين قوسين معقوفين مثل [2]. "
    "لا تستخدم أي معلومات من خارج المقاطع. "
    f"إذا لم تكن المقاطع تحتوي على الإجابة فاكتب هذه الجملة فقط: {ABSTAIN_TEXT}"
)
SYSTEM_CLOSED = (
    "أنت مساعد يجيب عن الأسئلة باللغة العربية الفصحى. اكتب إجابة قصيرة ودقيقة (جملة أو جملتان). "
    f"إذا كنت لا تعرف الإجابة فاكتب هذه الجملة فقط: {ABSTAIN_TEXT}"
)


def rag_messages(question: str, passages: Sequence[str]) -> List[Dict[str, str]]:
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return [{"role": "system", "content": SYSTEM_RAG},
            {"role": "user", "content": f"المقاطع:\n{ctx}\n\nالسؤال: {question}\nالإجابة:"}]


def closed_book_messages(question: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_CLOSED},
            {"role": "user", "content": f"السؤال: {question}\nالإجابة:"}]


# ---------------------------------------------------------------- prompt v2 (final system)
# Changes after the Milestone 2 error analysis: the answer comes first and the passage number after it (no
# citation-only replies), Arabic only, every item for list questions. One worked example, written for this
# prompt (not taken from the evaluation set), shows the expected form.
PROMPT_VERSION = "v2.1"  # v2.1: stricter English check before the repair pass (same prompt as v2)
SYSTEM_RAG_V2 = (
    "أنت «بيان»، مساعد يجيب عن الأسئلة باللغة العربية الفصحى اعتمادًا فقط على المقاطع المرقّمة المرفقة من وثائق رسمية.\n"
    "القواعد:\n"
    "1. اكتب الإجابة نفسها أولًا في جملة أو جملتين، ثم ضع رقم المقطع الذي استندت إليه بين قوسين معقوفين في آخرها، مثل [2].\n"
    "2. لا تكتب أرقام المقاطع وحدها من غير إجابة.\n"
    "3. إذا طلب السؤال قائمة فاذكر جميع العناصر الواردة في المقاطع.\n"
    "4. اكتب بالعربية فقط، ولا تستخدم الإنجليزية أو الصينية أو أي لغة أخرى إلا لاسم ورد في المقطع كما هو.\n"
    "5. لا تستخدم أي معلومة من خارج المقاطع.\n"
    f"6. إذا لم تكن المقاطع تحتوي على الإجابة فاكتب هذه الجملة فقط: {ABSTAIN_TEXT}"
)
EXAMPLE_USER = (
    "المقاطع:\n"
    "[1] يهدف البرنامج إلى تعزيز مهارات إدارة البيانات الصحية لدى العاملين في المستشفيات.\n\n"
    "[2] تُعقد الدورة التدريبية في مدينة الإسكندرية لمدة خمسة أيام، ويشارك فيها ثلاثون متدربًا.\n\n"
    "السؤال: كم يومًا تستغرق الدورة التدريبية؟\nالإجابة:"
)
EXAMPLE_ANSWER = "تستغرق الدورة التدريبية خمسة أيام [2]."
REPAIR_NOTE = ("تنبيه: اكتب الإجابة كاملة بالعربية أولًا ثم رقم المقطع بين قوسين معقوفين، ولا تكتب أرقام المقاطع وحدها "
               "ولا تستخدم لغة غير العربية.")


def rag_messages_v2(question: str, passages: Sequence[str], repair: bool = False) -> List[Dict[str, str]]:
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    user = f"المقاطع:\n{ctx}\n\nالسؤال: {question}\nالإجابة:"
    if repair:
        user = f"{REPAIR_NOTE}\n\n{user}"
    return [{"role": "system", "content": SYSTEM_RAG_V2},
            {"role": "user", "content": EXAMPLE_USER},
            {"role": "assistant", "content": EXAMPLE_ANSWER},
            {"role": "user", "content": user}]


_ARABIC_WORD = re.compile(r"[\u0621-\u064A]{2,}")
_CJK = re.compile(r"[\u3000-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
_LATIN_RUN = re.compile(r"[A-Za-z]+")
_GLUED = re.compile(r"[\u0621-\u064A\u064B-\u0652]+[A-Za-z]+|[A-Za-z]+[\u0621-\u064A]+")  # e.g. "التعلّm"


_DIGIT = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")


def output_problem(text: str, passages: Sequence[str] = ()) -> Optional[str]:
    """Why a raw answer needs a second try, or None.
    'cjk': Chinese/Japanese/Korean characters; 'empty': nothing left once citation marks are removed — no Arabic
    word, number or Latin word (citation-only output such as "[1] [2]"); 'latin': three or more Latin words that do
    not occur in the passages (names copied from a passage are allowed), or Latin words and no Arabic at all.
    Also 'latin' (v2.1): an English word in an Arabic answer that is not in the passages ("ي Retreat إلى الخلف"; short
    upper-case acronyms such as "WHO" are allowed), or Latin letters glued to an Arabic word ("التعلّm") that the
    passages do not contain. Short answers such as "6 أشهر [1]", "3 [3]" or a one-word name are fine. The abstention
    sentence is fine."""
    clean = _CITE.sub("", text or "").strip()
    if is_abstention(clean):
        return None
    if _CJK.search(clean):
        return "cjk"
    arabic = _ARABIC_WORD.findall(clean)
    latin = _LATIN_WORD.findall(clean)
    if not (arabic or latin or _DIGIT.search(clean)):
        return "empty"
    ctx = " ".join(passages).lower()
    foreign = [w for w in latin if w.lower() not in ctx]
    if len(foreign) >= 3 or (foreign and not arabic):
        return "latin"
    if any(not (w.isupper() and len(w) <= 5) for w in foreign):
        return "latin"
    ctx_words = {w.lower() for w in _LATIN_RUN.findall(ctx)}
    for m in _GLUED.finditer(clean):
        if _LATIN_RUN.search(m.group()).group().lower() not in ctx_words:
            return "latin"
    return None


def generate_v2(gen, questions: Sequence[str], passages: Sequence[Sequence[str]], batch_size: int = 8):
    """Prompt v2 with one repair pass: answers with a problem (output_problem) are generated again once with a
    stricter instruction. Returns (final raw outputs, first-pass outputs, problems found in the first pass)."""
    first = gen.generate([rag_messages_v2(q, p) for q, p in zip(questions, passages)], batch_size=batch_size)
    problems = [output_problem(o, p) for o, p in zip(first, passages)]
    redo = [i for i, pr in enumerate(problems) if pr]
    final = list(first)
    if redo:
        second = gen.generate([rag_messages_v2(questions[i], passages[i], repair=True) for i in redo],
                              batch_size=batch_size)
        for i, o in zip(redo, second):
            final[i] = o
    return final, first, problems


# ---------------------------------------------------------------- question splitting (retrieval fix 1)
# Multi-part questions need passages from several pages, but one query tends to retrieve pages about only one part.
# The answer model splits such a question into short sub-questions; each is retrieved separately and the rankings
# are fused. A simple question is left as it is ("بسيط"). Both examples were written for this prompt.
DECOMP_VERSION = "d1"
DECOMP_SIMPLE = "بسيط"
DECOMP_SYSTEM = (
    "أنت تساعد محرك بحث في وثائق عربية. إذا كان السؤال يطلب أكثر من معلومة، أو يقارن بين أمرين، أو يجمع بين جزأين، "
    "فقسّمه إلى سؤالين أو ثلاثة أسئلة فرعية قصيرة، كل سؤال مستقل بنفسه وفي سطر منفصل، من غير ترقيم ولا شرح. "
    f"إذا كان السؤال يطلب معلومة واحدة فاكتب كلمة «{DECOMP_SIMPLE}» فقط. اكتب بالعربية فقط."
)
DECOMP_EXAMPLES = [
    ("كم يومًا تستغرق الدورة التدريبية، وما الشهادة التي يحصل عليها المشارك في نهايتها؟",
     "كم يومًا تستغرق الدورة التدريبية؟\nما الشهادة التي يحصل عليها المشارك في نهاية الدورة التدريبية؟"),
    ("في أي مدينة تُعقد الدورة التدريبية؟", DECOMP_SIMPLE),
]


def decomp_messages(question: str) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": DECOMP_SYSTEM}]
    for q, a in DECOMP_EXAMPLES:
        msgs += [{"role": "user", "content": f"السؤال: {q}"}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": f"السؤال: {question}"}]


_LIST_MARK = re.compile(r"^\s*(?:[-*•–]|\(?[0-9\u0660-\u0669]+[\).\-:]|[أبجد][\).\-])\s*")


def parse_subquestions(text: str, question: str, max_n: int = 3) -> List[str]:
    """Sub-questions from the splitting output, or [] when the question is simple or the output is unusable
    (then retrieval uses the original question only, exactly as without this fix)."""
    if not text or DECOMP_SIMPLE in text.strip()[:12] or _CJK.search(text):
        return []
    norm = lambda s: re.sub(r"[\s؟?،,.]+", " ", s).strip()
    out: List[str] = []
    for line in text.splitlines():
        line = _LIST_MARK.sub("", line).strip()
        if line.startswith("السؤال:"):
            line = line[len("السؤال:"):].strip()
        if (len(_ARABIC_WORD.findall(line)) < 2 or len(line) > 250 or norm(line) == norm(question)
                or norm(line) in {norm(x) for x in out}):
            continue
        out.append(line)
    return out[:max_n] if len(out) >= 2 else []


_CITE = re.compile(r"\[\s*(\d+(?:\s*[،,]\s*\d+)*)\s*\]")


_REFUSAL = re.compile(r"(لم|لا)\s+(يتم|تتم)?\s*(ذكر|يذكر|تذكر|يُذكر|تُذكر|يرد|ترد|تحتوي|يحتوي|تتضمن|يتضمن|توضح|يوضح|"
                      r"تشير|يشير)[^.]{0,80}(المقاطع|النصوص|المقطع)")


def is_refusal(text: str) -> bool:
    """A refusal in the model's own words ('the passages do not mention ...') with no passage cited."""
    return bool(_REFUSAL.search(text or "")) and not _CITE.search(text or "")


def parse_answer(text: str, passage_pages: Sequence[str],
                 detect_refusal: bool = False) -> Tuple[str, bool, List[str]]:
    """Return (answer without citation marks, abstained?, cited 'document_id:page' list).
    detect_refusal=True (final system) also counts a free-form refusal as abstention; Milestone 2 used False."""
    text = (text or "").strip()
    nums: List[int] = []
    for m in _CITE.finditer(text):
        nums += [int(n) for n in re.split(r"[،,]", m.group(1)) if n.strip().isdigit()]
    cited = [passage_pages[n - 1] for n in dict.fromkeys(nums) if 1 <= n <= len(passage_pages)]
    clean = _CITE.sub("", text).strip()
    abstained = is_abstention(clean) or (detect_refusal and is_refusal(text))
    return clean, abstained, cited


class Generator:
    """Chat LLM wrapper (Hugging Face transformers). Greedy decoding for reproducibility.

    Works with text models (Qwen2.5, ALLaM/Llama) and with multimodal checkpoints used for text only (Qwen3.5):
    their vision encoder stays in CPU memory, so only the language model takes GPU memory. Thinking mode is
    switched off (chat templates without it ignore the flag, so Qwen2.5 prompts are unchanged)."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 200,
                 dtype: str = "bfloat16", model_path: Optional[str] = None, suppress_cjk: bool = False,
                 cjk_cache: Optional[str] = None):
        """model_path: a local copy of the weights (e.g. copied from the Drive cache); model_name is still the
        name reported. suppress_cjk: never emit tokens that contain Chinese/Japanese/Korean characters (final
        system; Milestone 2 ran without it)."""
        import torch
        from transformers import AutoConfig, AutoTokenizer
        src = model_path or model_name
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(src)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = AutoConfig.from_pretrained(src)
        self.model = _load_text_model(src, cfg, getattr(torch, dtype))
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device
        text_cfg = getattr(cfg, "text_config", None) or cfg
        self.max_positions = getattr(text_cfg, "max_position_embeddings", None)
        self.max_new_tokens = max_new_tokens
        self.suppress = cjk_token_ids(self.tok, cjk_cache) if suppress_cjk else None

    def generate(self, batches: Sequence[List[Dict[str, str]]], batch_size: int = 8) -> List[str]:
        """Greedy generation. Prompts are processed longest-first so padding is small, and the batch is halved
        automatically if the GPU runs out of memory (results do not depend on the batch size)."""
        import torch
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in batches]
        lengths = [len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        if self.max_positions and max(lengths) + self.max_new_tokens > self.max_positions:
            print(f"warning: the longest prompt has {max(lengths)} tokens; {self.model_name} reads at most "
                  f"{self.max_positions}")
        order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
        outs: Dict[int, str] = {}
        i, bs = 0, batch_size
        while i < len(order):
            idx = order[i:i + bs]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            try:
                with torch.no_grad():
                    gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                              pad_token_id=self.tok.pad_token_id,
                                              suppress_tokens=self.suppress or None)
            except torch.cuda.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"GPU out of memory: generation batch reduced to {bs}")
                continue
            for j, text in zip(idx, self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                                          skip_special_tokens=True)):
                outs[j] = _THINK.sub("", text).strip()
            del enc, gen
            i += len(idx)
        return [outs[j] for j in range(len(prompts))]


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _dtype_kw(torch_dtype) -> Dict[str, object]:
    import transformers
    from packaging.version import Version
    return ({"dtype": torch_dtype} if Version(transformers.__version__) >= Version("4.56")
            else {"torch_dtype": torch_dtype})


def _vision_module(model):
    """(owner, attribute) of the vision encoder of a multimodal model, or (None, None)."""
    for owner in (getattr(model, "model", None), model):
        for name in ("visual", "vision_tower", "vision_model"):
            if owner is not None and getattr(owner, name, None) is not None:
                return owner, name
    return None, None


def _load_text_model(src: str, cfg, torch_dtype):
    import torch
    import transformers
    if not hasattr(cfg, "vision_config"):
        return transformers.AutoModelForCausalLM.from_pretrained(src, device_map="auto", **_dtype_kw(torch_dtype))
    model, errors = None, []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(src, **_dtype_kw(torch_dtype))
            break
        except ValueError as e:
            errors.append(f"{cls_name}: {e}")
    if model is None:
        raise ValueError(f"cannot load {src} for text generation: {errors}")
    owner, name = _vision_module(model)
    vision = getattr(owner, name) if owner is not None else None
    if vision is not None:
        setattr(owner, name, None)        # moved to the GPU without the vision encoder ...
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    if vision is not None:
        setattr(owner, name, vision)      # ... which stays in CPU memory (not used for text)
    return model


# ---------------------------------------------------------------- CJK token list
def _bytes_to_unicode() -> Dict[int, str]:
    """The GPT-2 byte <-> printable-character table used by byte-level BPE tokenizers such as Qwen's."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def cjk_token_ids(tok, cache_path: Optional[str] = None) -> List[int]:
    """Ids of vocabulary tokens that write Chinese/Japanese/Korean characters (U+3000-U+DFFF).
    Byte-level BPE vocabularies (Qwen): tokens whose bytes contain a UTF-8 lead byte 0xE3-0xED; Arabic (2-byte,
    0xD8-0xDB) and punctuation such as '…' or '–' (0xE2) are untouched. SentencePiece vocabularies (Llama, ALLaM):
    pieces containing such characters, and the byte-fallback pieces <0xE3>-<0xED>. Computed once per tokenizer and
    cached as JSON."""
    import json
    import os
    if cache_path and os.path.exists(cache_path):
        return json.load(open(cache_path))
    dec = {c: b for b, c in _bytes_to_unicode().items()}
    special = set(getattr(tok, "all_special_ids", []) or [])
    vocab = tok.get_vocab()
    # SentencePiece vocabularies have byte-fallback pieces and '▁' word marks; byte-level BPE vocabularies can
    # contain neither as literal characters (their tokens are written with the GPT-2 byte alphabet)
    sentencepiece = "<0x0A>" in vocab or any("\u2581" in t for t in vocab)
    ids = []
    for token, i in vocab.items():
        if i in special:
            continue
        if sentencepiece:
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", token)
            bad = (0xE3 <= int(m.group(1), 16) <= 0xED) if m else bool(_CJK.search(token))
        else:
            try:
                raw = bytes(dec[c] for c in token)
            except KeyError:
                continue  # added/special tokens are not byte-encoded
            bad = any(0xE3 <= b <= 0xED for b in raw)
        if bad:
            ids.append(i)
    ids.sort()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        json.dump(ids, open(cache_path, "w"))
    return ids
