"""Small RAG layer: retrieve sourced tax references (BM25), then answer only from what was retrieved."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .llm import LLMClient, LLMUnavailable

REFERENCES_PATH = Path(__file__).resolve().parent.parent / "data" / "tax_references.json"
STOP = set("the a an of is are and or to in on for i my can do does what how when which be it with from at by must "
           "ما هي هو كم في من على عن هل كيف متى شو".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        w = re.sub(r"^(وال|بال|لل|ال)(?=\w{3})", "", w)          # Arabic article
        w = re.sub(r"(?<=[a-z]{3})s$", "", w)                     # simple English plural
        out.append(w.translate(str.maketrans("أإآةى", "اااهي")))
    return out


class ReferenceStore:
    def __init__(self, path: str | Path = REFERENCES_PATH):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.checked_on = data["checked_on"]
        self.items = [{**r, "title": data["sources"][r["source"]]["title"],
                       "url": data["sources"][r["source"]]["url"]} for r in data["references"]]
        self.docs = [Counter(tokens(f"{r['text']} {r['keywords']}")) for r in self.items]
        self.avg = sum(sum(d.values()) for d in self.docs) / len(self.docs)

    def search(self, query: str, k: int = 3) -> list[dict]:
        scored = []
        for item, doc in zip(self.items, self.docs):
            score, size = 0.0, sum(doc.values())
            for term in set(tokens(query)):
                if doc[term]:
                    df = sum(1 for d in self.docs if d[term])
                    idf = math.log(1 + (len(self.docs) - df + 0.5) / (df + 0.5))
                    score += idf * doc[term] * 2.5 / (doc[term] + 1.5 * (0.25 + 0.75 * size / self.avg))
            if score > 1.0:
                scored.append((score, item))
        return [i for _, i in sorted(scored, key=lambda s: -s[0])[:k]]


def cite(item: dict) -> str:
    return f"{item['title']}, {item['place']}"


def answer(question: str, store: ReferenceStore, llm: LLMClient) -> dict:
    """The AI answer is shown only if it cites retrieved references and adds no new numbers."""
    hits = store.search(question)
    if not hits:
        return {"text": "No matching reference was found. Please ask the accountant.", "references": [], "mode": "none"}
    context = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    if llm.online:
        try:
            text = llm.chat("Answer in the question's language using ONLY these references. Cite the id in square "
                            "brackets after each claim. If they do not answer it, say so and cite the closest one.\n" + context, question)
            cited = set(re.findall(r"\[([A-Z]+-[A-Z0-9]+)\]", text))
            plain = re.sub(r"\[[A-Z]+-[A-Z0-9]+\]", "", text)

            def nums(s):
                return {Decimal(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}
            if cited and cited <= {h["id"] for h in hits} and nums(plain) <= nums(context + question):
                return {"text": text, "references": hits, "mode": "ai, citations checked"}
        except LLMUnavailable:
            pass
    return {"text": "\n\n".join(f"{h['text']} [{h['id']}]" for h in hits), "references": hits, "mode": "references only"}
