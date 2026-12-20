"""Izlusek kode Antimony iz odgovora jezikovnega modela.

Naloge zahtevajo odgovor v enem bloku ```antimony. Modeli tega ne upostevajo
vedno: blok oznacijo drugace, dodajo razlago, vrnejo vec blokov ali pa kodo
vrnejo brez ograje. Vsa ta odstopanja ujamemo tu, da se ne mesajo med napake
modeliranja -- koliko modelov zgresi obliko odgovora, je rezultat zase
(polje follows_format).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
MODEL_BLOCK = re.compile(r"(^|\n)(\s*model\b.*?\bend\b)", re.DOTALL | re.IGNORECASE)

EXPECTED_TAGS = {"antimony", "ant"}


@dataclass
class Extraction:
    code: str = ""
    fence: str | None = None       # oznaka uporabljene ograje (None = brez ograje)
    n_blocks: int = 0              # koliko blokov kode je bilo v odgovoru
    follows_format: bool = False   # natanko en blok, oznacen z 'antimony'
    note: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.code.strip())


def _videti_kot_antimony(text: str) -> bool:
    return bool(re.search(r"\bend\b", text)) and ("->" in text or "=>" in text)


def extract(response: str) -> Extraction:
    if not response or not response.strip():
        return Extraction(note="prazen odgovor")

    bloki = [(tag.lower(), body) for tag, body in FENCE.findall(response)]
    out = Extraction(n_blocks=len(bloki))

    if bloki:
        izbran = next((b for b in bloki if b[0] in EXPECTED_TAGS and _videti_kot_antimony(b[1])), None)
        if izbran is None:
            izbran = next((b for b in bloki if _videti_kot_antimony(b[1])), None)
        if izbran is None:
            izbran = bloki[0]
        out.fence, out.code = izbran[0], izbran[1].strip()
        out.follows_format = len(bloki) == 1 and izbran[0] in EXPECTED_TAGS
        if not out.follows_format:
            if len(bloki) > 1:
                out.note = f"odgovor vsebuje {len(bloki)} blokov kode"
            else:
                out.note = f"blok ni oznacen z 'antimony' (oznaka: '{izbran[0] or 'brez'}')"
        return out

    m = MODEL_BLOCK.search(response)
    if m:
        out.code = m.group(2).strip()
        out.note = "odgovor nima bloka kode, model izlusen iz golega besedila"
        return out

    if _videti_kot_antimony(response):
        out.code = response.strip()
        out.note = "odgovor nima bloka kode in ne ovojnice 'model ... end'"
        return out

    out.note = "v odgovoru ni kode Antimony"
    return out