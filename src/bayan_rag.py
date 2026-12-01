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


_CITE = re.compile(r"\[\s*(\d+(?:\s*[،,]\s*\d+)*)\s*\]")


def parse_answer(text: str, passage_pages: Sequence[str]) -> Tuple[str, bool, List[str]]:
    """Return (answer without citation marks, abstained?, cited 'document_id:page' list)."""
    text = (text or "").strip()
    nums: List[int] = []
    for m in _CITE.finditer(text):
        nums += [int(n) for n in re.split(r"[،,]", m.group(1)) if n.strip().isdigit()]
    cited = [passage_pages[n - 1] for n in dict.fromkeys(nums) if 1 <= n <= len(passage_pages)]
    clean = _CITE.sub("", text).strip()
    return clean, is_abstention(clean), cited


class Generator:
    """Chat LLM wrapper (Hugging Face transformers). Greedy decoding for reproducibility."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 200,
                 dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), device_map="auto")
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, batches: Sequence[List[Dict[str, str]]], batch_size: int = 8) -> List[str]:
        import torch
        outs: List[str] = []
        for i in range(0, len(batches), batch_size):
            chunk = batches[i:i + batch_size]
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [o.strip() for o in outs]
