#!/usr/bin/env python
"""Generator specifikacij nalog (tasks/*.yaml).

Pravilnostne tabele so izpeljane iz logičnih funkcij v tej datoteki, ne prepisane
ročno -- 2-bitni seštevalnik ima 32 vrstic in ročno prepisovanje je vir napak.
Datoteke YAML so kljub temu del repozitorija (so berljive in jih je mogoče
pregledati), ta skripta pa jih le ponovno zgradi:

    .venv/bin/python scripts/gen_tasks.py

Sekvenčna naloga (sr_latch) ima namesto pravilnostne tabele zaporedje korakov,
ker pri pomnilni celici izhod ni funkcija trenutnih vhodov, ampak tudi stanja.

Imena polj sledijo naboru HumanEval (Chen et al., 2021 -- vir [51] v navodilih),
kolikor se vlogi polj ujemata:

    HumanEval            naš format        opomba
    task_id          ->  task_id
    prompt           ->  prompt            pri nas naravnojezikovni opis,
                                           pri HumanEval glava funkcije z docstringom
    canonical_solution-> canonical_solution pri nas pot do datoteke .ant
    test             ->  truth_table /     pri HumanEval izvedljiva koda Python,
                         sequence          pri nas deklarativna specifikacija
    entry_point      ->  inputs / outputs  pri HumanEval ime ene funkcije,
                                           pri nas vmesnik modela (zvrsti)

Izvoz v obliko z natanko petimi ključi HumanEval naredi scripts/export_jsonl.py.
"""

from __future__ import annotations

import itertools
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"

# Skupni del opisa: konvencija, od katere je odvisno avtomatsko ocenjevanje.
# Zapisan je v angleščini, ker so pozivi v angleščini -- tako jezik poziva ni
# dodatna spremenljivka v primerjavi med modeli (polje prompt_lang pove, kateri
# jezik je bil uporabljen, če bi to kasneje želeli preizkusiti tudi kot faktor).
CONVENTION = (
    "The inputs must be declared as boundary (constant) species, written with a "
    "leading $ in Antimony (for example $A), because the test harness sets their "
    "concentrations directly. Every output must be a floating species with an "
    "explicit degradation reaction. Use kinetic parameters within realistic ranges. "
    "Return only the Antimony model, in a single ```antimony code block."
)


def truth_table(inputs: list[str], fn) -> list[dict[str, int]]:
    """Zgradi popolno pravilnostno tabelo iz logične funkcije."""
    rows = []
    for combo in itertools.product([0, 1], repeat=len(inputs)):
        row = dict(zip(inputs, combo))
        row.update(fn(*combo))
        rows.append(row)
    return rows


def _row(row: dict[str, int], keys: list[str]) -> str:
    return "  - {" + ", ".join(f"{k}: {row[k]}" for k in keys) + "}"


def _description(text: str) -> str:
    return textwrap.indent(textwrap.fill(" ".join(text.split()), 76), "  ")


def write_combinational(
    task_id: str,
    name: str,
    difficulty: int,
    inputs: list[str],
    outputs: list[str],
    prompt: str,
    fn,
    t_end: int = 50,
) -> None:
    rows = truth_table(inputs, fn)
    text = f"""task_id: {task_id}
name: "{name}"
difficulty: {difficulty}
kind: combinational
prompt_lang: en
inputs:  [{", ".join(inputs)}]
outputs: [{", ".join(outputs)}]
prompt: >
{_description(prompt + " " + CONVENTION)}
# Pravilnostna tabela je zgenerirana s scripts/gen_tasks.py (ne urejaj ročno).
truth_table:
""" + "\n".join(_row(r, inputs + outputs) for r in rows) + f"""
canonical_solution: reference/{task_id}.ant
simulation:
  t_end: {t_end}        # h -- dovolj dolgo za ustalitev vseh stopenj vezja
  n_points: 200
  input_high: 100       # nM -- logična 1 na vhodu
  input_low: 0          # nM -- logična 0 na vhodu
"""
    (TASKS / f"{task_id}.yaml").write_text(text, encoding="utf-8")
    print(f"{task_id:12s} {len(rows):3d} vrstic, {len(inputs)} vhodov, {len(outputs)} izhodov")


# --- logične funkcije --------------------------------------------------------

def f_not(a):
    return {"Y": 1 - a}


def f_and(a, b):
    return {"Y": a & b}


def f_or(a, b):
    return {"Y": a | b}


def f_xor(a, b):
    return {"Y": a ^ b}


def f_full_adder(a, b, cin):
    return {"S": a ^ b ^ cin, "Cout": int(a + b + cin >= 2)}


def f_adder2bit(a1, a0, b1, b0, cin):
    total = (a1 * 2 + a0) + (b1 * 2 + b0) + cin
    return {"S1": (total >> 1) & 1, "S0": total & 1, "Cout": (total >> 2) & 1}


# --- sekvenčna naloga --------------------------------------------------------

SR_LATCH = """task_id: sr_latch
name: "Pomnilna celica SR"
difficulty: 5
kind: sequential
prompt_lang: en
inputs:  [S, R]
outputs: [Q]
prompt: >
""" + _description(
    "Build a model of a gene regulatory network that implements an SR latch "
    "(set-reset memory cell) built from two cross-coupled NOR gates. Inputs are "
    "species S (set) and R (reset); the output is species Q. Driving S high must "
    "set Q high, driving R high must set Q low, and when both S and R are low the "
    "circuit must hold its previous value of Q indefinitely. The initial state of "
    "the latch must be Q low. " + CONVENTION
) + """
# Sekvenčno vezje: ogrodje stanja med koraki NE ponastavlja, ampak simulacijo
# nadaljuje iz zadnjega stanja. Vsak korak traja step_t enot časa, pričakovana
# vrednost izhoda se preveri ob koncu koraka. Zaporedje preveri oba prehoda in
# oba načina pomnjenja -- to je tisto, česar pravilnostna tabela ne zajame.
sequence:
  - {S: 1, R: 0, Q: 1}   # postavi
  - {S: 0, R: 0, Q: 1}   # pomnjenje visoke vrednosti
  - {S: 0, R: 1, Q: 0}   # ponastavi
  - {S: 0, R: 0, Q: 0}   # pomnjenje nizke vrednosti
  - {S: 1, R: 0, Q: 1}   # ponovna postavitev
  - {S: 0, R: 0, Q: 1}   # pomnjenje visoke vrednosti
canonical_solution: reference/sr_latch.ant
simulation:
  step_t: 50            # h -- trajanje enega koraka zaporedja
  n_points: 200
  input_high: 100       # nM
  input_low: 0          # nM
"""


def main() -> None:
    TASKS.mkdir(exist_ok=True)

    write_combinational(
        "not", "Vrata NOT", 1, ["A"], ["Y"],
        "Build a model of a gene regulatory network that implements a logical NOT gate. "
        "The input is species A and the output is species Y, so that Y = NOT A.",
        f_not,
    )
    write_combinational(
        "and", "Vrata AND", 1, ["A", "B"], ["Y"],
        "Build a model of a gene regulatory network that implements a logical AND gate. "
        "The inputs are species A and B and the output is species Y, so that Y = A AND B.",
        f_and,
    )
    write_combinational(
        "or", "Vrata OR", 1, ["A", "B"], ["Y"],
        "Build a model of a gene regulatory network that implements a logical OR gate. "
        "The inputs are species A and B and the output is species Y, so that Y = A OR B.",
        f_or,
    )
    write_combinational(
        "xor", "Vrata XOR", 2, ["A", "B"], ["Y"],
        "Build a model of a gene regulatory network that implements a logical XOR gate. "
        "The inputs are species A and B and the output is species Y, so that Y = A XOR B.",
        f_xor,
    )
    write_combinational(
        "full_adder", "Polni seštevalnik", 3, ["A", "B", "Cin"], ["S", "Cout"],
        "Build a model of a gene regulatory network that implements a full adder. "
        "The inputs are species A, B and Cin, and the outputs are species S (the sum) "
        "and Cout (the carry out), so that S = A XOR B XOR Cin and "
        "Cout = (A AND B) OR (A AND Cin) OR (B AND Cin).",
        f_full_adder,
    )
    write_combinational(
        "adder2bit", "2-bitni seštevalnik", 4,
        ["A1", "A0", "B1", "B0", "Cin"], ["S1", "S0", "Cout"],
        "Build a model of a gene regulatory network that implements a 2-bit ripple-carry "
        "adder. It adds the two-bit number (A1 A0) and the two-bit number (B1 B0) together "
        "with the carry-in Cin, where A1 and B1 are the most significant bits. The inputs "
        "are species A1, A0, B1, B0 and Cin, and the outputs are species S1 and S0 (the "
        "two-bit sum) and Cout (the carry out).",
        f_adder2bit,
        t_end=80,
    )

    (TASKS / "sr_latch.yaml").write_text(SR_LATCH, encoding="utf-8")
    print(f"{'sr_latch':12s}   6 korakov, 2 vhoda, 1 izhod (sekvenčno)")


if __name__ == "__main__":
    main()
