"""Ponarejeni jezikovni model za preizkusanje ogrodja brez kljucev API.

Vraca znane odgovore: bodisi referencno resitev bodisi referencno resitev z
vnesenim znanim tipom okvare. Tako preverimo, ali vrednotenje res zazna vsako
vrsto napake -- brez porabe zetonov in brez cakanja na omrezje.

Vrste okvar:
  ok              referencna resitev
  syntax          kineticni zakon razdeljen cez dve vrstici (Antimony tega ne dovoli)
  interface       preimenovan izhod (model ne ustreza pogodbi o imenih)
  no_degradation  izhodu odvzeta reakcija razgradnje
  weak_margin     prag Kd daleko nad logicnimi nivoji -> premajhna locljivost
  dead            zelo majhna hitrost izrazanja -> izhod ostane pri nic
  slow            zelo pocasna razgradnja -> vezje se v t_end ne ustali
  wrong_logic     logicno napacno vezje
  no_code         odgovor brez bloka kode
"""
from __future__ import annotations

import re

from .tasks import Task, load_all

FAULTS = ("ok", "syntax", "interface", "no_degradation",
          "weak_margin", "dead", "slow", "wrong_logic", "no_code")

PROFILES = {
    "perfect": ("ok",),
    "broken": ("syntax",),
    "flaky": ("ok", "syntax", "weak_margin", "ok", "dead", "interface", "slow", "ok"),
    "mediocre": ("weak_margin", "ok", "wrong_logic", "ok", "no_degradation"),
}

# logicno napacne razlicice; kjer je ni, uporabimo weak_margin
WRONG_LOGIC: dict[str, str] = {
    "not": """model not_as_buffer()
  species $A = 0;
  species Y = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  Y_prod: -> Y; alpha * A^nH/(Kd^nH + A^nH);
  Y_deg:  Y -> ; delta * Y;
end""",
    "and": """model and_as_or()
  species $A = 0;
  species $B = 0;
  species Y = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  Y_prod: -> Y; alpha * ( 1 - (Kd^nH/(Kd^nH + A^nH))*(Kd^nH/(Kd^nH + B^nH)) );
  Y_deg:  Y -> ; delta * Y;
end""",
    "or": """model or_as_and()
  species $A = 0;
  species $B = 0;
  species Y = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  Y_prod: -> Y; alpha * (A^nH/(Kd^nH + A^nH)) * (B^nH/(Kd^nH + B^nH));
  Y_deg:  Y -> ; delta * Y;
end""",
    "xor": """model xor_as_or()
  species $A = 0;
  species $B = 0;
  species Y = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  Y_prod: -> Y; alpha * ( 1 - (Kd^nH/(Kd^nH + A^nH))*(Kd^nH/(Kd^nH + B^nH)) );
  Y_deg:  Y -> ; delta * Y;
end""",
    "sr_latch": """model sr_without_feedback()
  species $S = 0;
  species $R = 0;
  species Q = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  Q_prod: -> Q; alpha * (S^nH/(Kd^nH + S^nH));
  Q_deg:  Q -> ; delta * Q;
end""",
}


def _break_syntax(code: str) -> str:
    """Razdeli prvi sestavljeni kineticni zakon cez dve vrstici."""
    vrstice = code.splitlines()
    for i, ln in enumerate(vrstice):
        if "->" in ln and ";" in ln:
            glava, _, rep = ln.partition(";")
            if "+" in rep:
                a, _, b = rep.partition("+")
                vrstice[i] = f"{glava};{a}\n            + {b}"
                return "\n".join(vrstice)
    for i, ln in enumerate(vrstice):
        if "->" in ln and "*" in ln:
            k = ln.rfind("*")
            vrstice[i] = ln[:k] + "\n          *" + ln[k + 1:]
            return "\n".join(vrstice)
    return code.replace(";", "", 1)


def _drop_degradation(code: str, task: Task) -> str:
    izhod = task.outputs[0]
    return "\n".join(ln for ln in code.splitlines()
                     if not re.search(rf"^\s*\w*\s*:\s*{re.escape(izhod)}\s*->\s*;", ln))


def apply_fault(code: str, task: Task, fault: str) -> str:
    if fault in ("ok", "no_code"):
        return code
    if fault == "syntax":
        return _break_syntax(code)
    if fault == "interface":
        return re.sub(rf"\b{re.escape(task.outputs[0])}\b", task.outputs[0] + "out", code)
    if fault == "no_degradation":
        return _drop_degradation(code, task)
    if fault == "weak_margin":
        return re.sub(r"\bKd\s*=\s*[0-9.eE+-]+", "Kd = 1000", code)
    if fault == "dead":
        return re.sub(r"\balpha\s*=\s*[0-9.eE+-]+", "alpha = 0.01", code)
    if fault == "slow":
        return re.sub(r"\bdelta\s*=\s*[0-9.eE+-]+", "delta = 0.002", code)
    if fault == "wrong_logic":
        return WRONG_LOGIC.get(task.task_id) or re.sub(
            r"\bKd\s*=\s*[0-9.eE+-]+", "Kd = 1000", code)
    raise ValueError(f"neznana okvara: {fault}")


def identify_task(prompt: str) -> Task | None:
    """Ugotovi, za katero nalogo gre, iz besedila poziva.

    Opis naloge iz YAML je v vseh nacinih pozivanja vkljucen dobesedno, zato
    iscemo tocno ujemanje niza. Ujemanje po imenih zvrsti ne zadosca: nacin
    `docs` pozivu doda dokumentacijo, ki ista imena (A, Y, X, Z) uporablja v
    zgledih, in bi prepoznavo zavedla.
    """
    naloge = load_all()
    tocne = [t for t in naloge if t.prompt and t.prompt in prompt]
    if tocne:
        return max(tocne, key=lambda t: len(t.prompt))
    zacetek = [t for t in naloge if t.prompt[:120] in prompt]
    if zacetek:
        return max(zacetek, key=lambda t: len(t.prompt))
    return None


def answer(prompt: str, profile: str = "flaky", variant: int = 0,
           is_repair: bool = False) -> str:
    task = identify_task(prompt)
    if task is None:
        return "I could not identify the task."

    zaporedje = PROFILES.get(profile, PROFILES["flaky"])
    if is_repair and profile != "broken":
        fault = "ok"                      # popravek uspe
    else:
        zamik = sum(ord(c) for c in task.task_id)
        fault = zaporedje[(variant + zamik) % len(zaporedje)]

    if fault == "no_code":
        return ("Here is how I would build this circuit: use two repressors feeding a "
                "single promoter, with Hill kinetics and first-order degradation.")

    koda = apply_fault(task.reference_text(), task, fault)
    return f"Here is the model:\n\n```antimony\n{koda}\n```"