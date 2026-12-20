"""Trije nacini pozivanja jezikovnega modela.

  base    "samo opis"              -- polje `prompt` iz tasks/*.yaml, nespremenjeno
  docs    "opis z dokumentacijo"   -- opis + kratka dokumentacija Antimonyja in
                                      Hillove kinetike
  repair  "popravki ob napakah"    -- kot docs, ob neuspehu pa do N krogov
                                      popravkov s konkretno povratno informacijo
                                      iz simulacije

Opis naloge je v vseh treh nacinih isti in pride iz YAML -- razlika med `base`
in `docs` je torej razlika v znanju o JEZIKU IN MODELIRANJU, ne v specifikaciji
naloge. To je treba v porocilu povedati, sicer je primerjava videti kot
primerjava dveh razlicnih nalog.

Pogovor tece v anglescini, ker so pozivi v tasks/*.yaml v anglescini
(polje prompt_lang); jezik poziva tako ni dodatna spremenljivka.
"""

from __future__ import annotations

from dataclasses import dataclass

from .metrics import MIN_MARGIN, Metrics
from .tasks import Task

MODES: tuple[str, ...] = ("base", "docs", "repair")
MODE_LABELS = {
    "base": "samo opis",
    "docs": "opis z dokumentacijo",
    "repair": "opis, dokumentacija in popravki",
}

SYSTEM = (
    "You are an expert in synthetic biology and computational modelling of gene "
    "regulatory networks. You write deterministic ODE models in the Antimony "
    "language that run in Tellurium. You answer with the model only."
)

ANTIMONY_DOCS = """\
REFERENCE: THE ANTIMONY LANGUAGE

A model has this shape:

```
model my_model()
  // a comment
  species $A = 0;        // boundary species: constant, set by the harness
  species Y = 0;         // floating species with an initial value
  k1 = 1.0;              // a global parameter
  R1: -> Y; k1;          // production: no reactant
  R2: Y -> ; d*Y;        // degradation: no product
  R3: A -> B; k*A;       // conversion
end
```

Rules that are easy to get wrong:

* Every rate law must be written on ONE line. Antimony does not allow an
  expression to continue onto the next line.
* Every statement ends with a semicolon.
* Use `^` for exponentiation, not `**`.
* A species that appears only in a rate law (a regulator) does not have to be
  listed as a reactant; Antimony adds it as a modifier by itself.
* Writing `$A = 0;` creates a PARAMETER, not a boundary species. To get a
  boundary species write `species $A = 0;` or `const species A = 0;`.
* Comments start with `//`.
* Do not wrap the model in Python and do not call Tellurium.

REFERENCE: HILL KINETICS FOR GENE CIRCUITS

Activation (X promotes expression):   alpha * X^n / (Kd^n + X^n)
Repression (X inhibits expression):   alpha * Kd^n / (Kd^n + X^n)
Protein degradation:                  delta * Y

Logic on a single promoter:

    NOT X     ->  alpha * Kd^n/(Kd^n + X^n)
    X AND Z   ->  alpha * (X^n/(Kd^n+X^n)) * (Z^n/(Kd^n+Z^n))
    X OR Z    ->  alpha * (1 - (Kd^n/(Kd^n+X^n)) * (Kd^n/(Kd^n+Z^n)))
    X NOR Z   ->  alpha * (Kd^n/(Kd^n+X^n)) * (Kd^n/(Kd^n+Z^n))

Build larger circuits from several genes: every intermediate logic function is
its own species with its own production and degradation reaction.

Suggested parameters (time in hours, concentration in nM, logic HIGH = 100 nM):

    alpha = 50    nM/h    maximal expression rate
    Kd    = 20    nM      threshold, between the LOW and HIGH input levels
    n     = 2             cooperativity
    delta = 0.5   1/h     degradation; steady state alpha/delta = 100 nM

EXAMPLE (a gene driven by an activator Z; this is NOT one of the tasks):

```antimony
model activated_gene()
  species $Z = 0;
  species P = 0;
  alpha = 50; Kd = 20; nH = 2; delta = 0.5;
  P_prod: -> P; alpha * Z^nH/(Kd^nH + Z^nH);
  P_deg:  P -> ; delta * P;
end
```"""


@dataclass
class Prompt:
    system: str
    user: str


def build(task: Task, mode: str) -> Prompt:
    if mode not in MODES:
        raise ValueError(f"neznan nacin: {mode}; na voljo {MODES}")
    user = task.prompt
    if mode in ("docs", "repair"):
        user = f"{task.prompt}\n\n{ANTIMONY_DOCS}"
    return Prompt(system=SYSTEM, user=user)


# ---------------------------------------------------------------------
def feedback(m: Metrics, task: Task, max_rows: int = 8) -> str:
    """Povratna informacija za nacin `repair` (v anglescini, kot pogovor)."""
    if not m.feasible:
        head = {
            "load": "Your model does not compile as Antimony.",
            "interface": "Your model does not expose the required species names.",
            "simulation": "Your model compiles but the simulation fails.",
            "timeout": "Your model did not finish simulating within the time limit.",
            "crash": "Simulating your model crashed the solver.",
            "no_code": "No Antimony code could be found in your answer.",
        }.get(m.error_kind or "", "Your model could not be evaluated.")
        hint = ""
        if m.error_kind == "load":
            hint = (
                "\nA frequent cause is a rate law split across two lines: in Antimony "
                "every rate law must be on a single line. Other causes are a missing "
                "semicolon or an undefined symbol."
            )
        return f"{head}\n\nError message:\n{(m.error or '')[:1200]}{hint}\n\nPlease fix the model."

    lines = [
        "Your model compiles and simulates, but it does not meet the specification.",
        f"Truth-table accuracy: {m.cell_accuracy:.0%} ({m.n_correct}/{m.n_cells} cells correct).",
    ]

    degenerate = [o for o, om in m.per_output.items() if om.degenerate]
    if degenerate:
        lines.append(
            f"These outputs barely change across the test cases, so they carry no "
            f"information: {', '.join(degenerate)}."
        )
    if m.margin == m.margin and 0 <= m.margin < MIN_MARGIN:
        lines.append(
            f"The separation between logic 0 and logic 1 is only {m.margin:.1f} nM; "
            f"at least {MIN_MARGIN:.0f} nM is required."
        )
    if not m.settled:
        lines.append(
            "The outputs have not reached steady state by the end of each test case. "
            "Increase the degradation rate so the circuit settles faster."
        )

    wrong = []
    for i, step in enumerate(task.steps):
        bad = {
            o: (m.predicted[i][o], exp)
            for o, exp in step.expected.items()
            if m.predicted[i][o] != exp
        }
        if bad:
            ins = ", ".join(f"{k}={'HIGH' if v else 'LOW'}" for k, v in step.bits.items())
            det = "; ".join(
                f"{o} = {m.measured[i][o]:.1f} nM (read as {got}, expected {exp})"
                for o, (got, exp) in bad.items()
            )
            wrong.append(f"  - {ins}: {det}")
    if wrong:
        lines.append("Incorrect cases:")
        lines.extend(wrong[:max_rows])
        if len(wrong) > max_rows:
            lines.append(f"  ... and {len(wrong) - max_rows} more.")

    thr = ", ".join(f"{o}: {om.threshold:.1f} nM" for o, om in m.per_output.items())
    lines.append(f"(Logic levels were read with these thresholds -- {thr}.)")
    lines.append("Please return a corrected model.")
    return "\n".join(lines)


def repair_prompt(task: Task, fb: str, attempt: int) -> str:
    return (
        f"Attempt {attempt} did not satisfy the specification.\n\n{fb}\n\n"
        f"Keep the required interface: inputs {', '.join(task.inputs)} as boundary "
        f"species, outputs {', '.join(task.outputs)} as floating species with "
        f"degradation. Logic LOW is {task.input_low:.0f} nM and logic HIGH is "
        f"{task.input_high:.0f} nM. Return only the corrected Antimony model, in a "
        f"single ```antimony code block."
    )