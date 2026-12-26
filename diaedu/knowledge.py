"""Shared, reproducible lexical retrieval over a small draft research corpus."""
from __future__ import annotations

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_cards(path: Path = DATA / "knowledge.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def retrieve(query: str, cards: list[dict], k: int = 4) -> list[dict]:
    """Same retrieved context for each experimental arm; deterministic tie-break."""
    q = words(query)
    ranked = sorted(cards, key=lambda c: (
        -len(q & words(c["title"] + " " + c["keywords"])),
        -len(q & words(c["text"])), c["id"]))
    return ranked[:k]


def format_cards(cards: list[dict]) -> str:
    return "\n".join(f'[{c["id"]}] {c["title"]}: {c["text"]} Source: {c["source"]}'
                     for c in cards)
