"""Metrike za vrednotenje generiranega modela vezja.

Merimo stiri reci:
  1. IZVEDLJIVOST  -- ali se model prevede in simulira (bench/simulate.py),
  2. PRAVILNOST    -- ujemanje s pravilnostno tabelo oziroma zaporedjem,
  3. UPORABNOST    -- locljivost med logicno 0 in 1 ter ustalitev izhoda,
  4. ODSTOPANJE    -- razlika casovnega poteka od referencne resitve.

Digitalizacija izhoda
---------------------
Izhod je zvezna koncentracija, pravilnostna tabela pa zahteva bita 0/1.
Prag mora biti relativen, da ne kaznujemo modelov z drugacnim merilom
koncentracij. Na voljo sta dve pravili:

  "gap" (privzeto)  Izmerjene vrednosti uredimo, poiscemo najvecjo vrzel med
                    sosednjima in prag postavimo v njeno geometrijsko sredino.
                    To je iskanje dveh gruc (nizki in visoki nivo), brez
                    poljubnih konstant.
  "geometric"       prag = sqrt(min * max) cez vse korake.

Privzeto je "gap", ker "geometric" napacno oceni nase lastne referencne
resitve pri petih izhodih od desetih: v kaskadi logicna nicla ni 0 nM, ampak
do ~10 nM (puscanje promotorjev se sesteva), najnizja izmerjena vrednost pa
ostane blizu 0 nM, zato pade prag pod nivo logicne nicle.

Poleg pravilne klasifikacije zahtevamo LOCLJIVOST: najnizja logicna enica mora
biti vsaj MIN_MARGIN nad najvisjo logicno niclo. Vezje, ki ima "0" pri 48 nM in
"1" pri 52 nM, je formalno pravilno, a v kaskadi neuporabno.

MIN_MARGIN je vir resnice za scripts/export_jsonl.py.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .simulate import SimResult
from .tasks import Task

MIN_MARGIN = 10.0      # zahtevana locljivost med 0 in 1, v nM
FLOOR = 0.1            # spodnja meja pri geometrijski sredini (izhod je lahko tocno 0)
SETTLE_TOL = 0.02      # najvecje dovoljeno nihanje v zadnjih 10 % koraka
THRESHOLD_RULES = ("gap", "geometric")


def threshold_for(values: list[float], rule: str = "gap") -> float:
    """Prag za digitalizacijo izhoda (glej opis modula)."""
    if rule not in THRESHOLD_RULES:
        raise ValueError(f"neznano pravilo praga: {rule}")
    vmin = max(min(values), FLOOR)
    vmax = max(max(values), FLOOR)
    if rule == "geometric" or len(values) < 2:
        return math.sqrt(vmin * vmax)
    urejene = sorted(max(v, FLOOR) for v in values)
    lo, hi, naj = urejene[0], urejene[-1], -1.0
    for a, b in zip(urejene, urejene[1:]):
        if b - a > naj:
            lo, hi, naj = a, b, b - a
    return math.sqrt(lo * hi)


@dataclass
class OutputMetrics:
    name: str
    threshold: float = float("nan")
    vmin: float = float("nan")
    vmax: float = float("nan")
    low_max: float = float("nan")    # najvisja vrednost tam, kjer pricakujemo 0
    high_min: float = float("nan")   # najnizja vrednost tam, kjer pricakujemo 1
    margin: float = float("nan")     # high_min - low_max, v nM
    accuracy: float = 0.0
    n_correct: int = 0
    n_cells: int = 0
    degenerate: bool = True          # nima uporabnega dinamicnega obmocja
    nrmse: float = float("nan")


@dataclass
class Metrics:
    task_id: str
    feasible: bool = False
    error_kind: str | None = None
    error: str | None = None
    cell_accuracy: float = 0.0
    n_correct: int = 0
    n_cells: int = 0
    exact_match: bool = False
    rows_correct: int = 0
    margin: float = float("nan")
    separation_ok: bool = False
    settled: bool = False
    max_drift: float = float("nan")
    nrmse: float = float("nan")
    per_output: dict[str, OutputMetrics] = field(default_factory=dict)
    measured: list[dict[str, float]] = field(default_factory=list)
    predicted: list[dict[str, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["per_output"] = {k: asdict(v) for k, v in self.per_output.items()}
        return d

    def summary(self) -> str:
        if not self.feasible:
            return f"NEIZVEDLJIV [{self.error_kind}] {(self.error or '')[:80]}"
        return (f"tocnost={self.cell_accuracy:5.1%} ({self.n_correct}/{self.n_cells})  "
                f"rob={self.margin:6.1f} nM  locljivost={'da' if self.separation_ok else 'NE'}  "
                f"ustaljeno={'da' if self.settled else 'NE'}  NRMSE={self.nrmse:.3f}")


def evaluate(sim: SimResult, task: Task, reference: SimResult | None = None,
             rule: str = "gap") -> Metrics:
    """Izracunaj vse metrike za en simuliran model."""
    m = Metrics(task_id=task.task_id, n_cells=task.n_cells)

    if not sim.ok:
        m.error_kind, m.error = sim.error_kind, sim.error
        m.per_output = {o: OutputMetrics(name=o) for o in task.outputs}
        return m
    m.feasible = True

    # --- 1) izmerjene vrednosti ob koncu vsakega koraka + ustalitev ---
    drifts = []
    for i, _ in enumerate(task.steps):
        vrstica = {}
        for o in task.outputs:
            vrstica[o] = sim.final_value(o, i)
            i0, i1 = sim.step_slices[i]
            k = max(2, int(round((i1 - i0) * 0.1)))
            rep = sim.data[o][i1 - k:i1]                     # zadnjih 10 % koraka
            razpon = max(float(np.max(sim.data[o]) - np.min(sim.data[o])), 1.0)
            drifts.append(float(np.max(rep) - np.min(rep)) / razpon)
        m.measured.append(vrstica)
    m.max_drift = max(drifts) if drifts else float("nan")
    m.settled = bool(m.max_drift < SETTLE_TOL)

    # --- 2) digitalizacija in primerjava s pricakovanim ---
    m.predicted = [dict() for _ in task.steps]
    margins = []
    for o in task.outputs:
        vals = [v[o] for v in m.measured]
        om = OutputMetrics(name=o)
        om.vmin, om.vmax = float(min(vals)), float(max(vals))
        om.threshold = threshold_for(vals, rule)
        om.degenerate = (om.vmax - om.vmin) < MIN_MARGIN
        biti = [0] * len(vals) if om.vmax - om.vmin < 1e-9 else [int(v >= om.threshold) for v in vals]

        nicle, enice = [], []
        for i, korak in enumerate(task.steps):
            m.predicted[i][o] = biti[i]
            exp = korak.expected.get(o)
            if exp is None:
                continue
            om.n_cells += 1
            om.n_correct += int(biti[i] == exp)
            (enice if exp == 1 else nicle).append(vals[i])

        om.accuracy = om.n_correct / om.n_cells if om.n_cells else 0.0
        om.low_max = max(nicle) if nicle else float("nan")
        om.high_min = min(enice) if enice else float("nan")
        if nicle and enice:
            om.margin = om.high_min - om.low_max
            margins.append(om.margin)
        m.n_correct += om.n_correct
        m.per_output[o] = om

    m.cell_accuracy = m.n_correct / m.n_cells if m.n_cells else 0.0
    m.rows_correct = sum(1 for i, k in enumerate(task.steps)
                         if all(m.predicted[i][o] == e for o, e in k.expected.items()))
    m.margin = min(margins) if margins else float("nan")
    m.separation_ok = bool(m.margin == m.margin and m.margin >= MIN_MARGIN)
    m.exact_match = bool(m.cell_accuracy >= 1.0 and m.separation_ok)

    # --- 3) odstopanje od referencne resitve ---
    if reference is not None and reference.ok:
        per = []
        for o in task.outputs:
            if o not in sim.data or o not in reference.data:
                continue
            a = np.asarray(sim.data[o], dtype=float)
            b = np.asarray(reference.data[o], dtype=float)
            n = min(len(a), len(b))
            razpon = float(np.max(b[:n]) - np.min(b[:n])) if n else 0.0
            if n == 0 or razpon <= 1e-9:
                continue
            v = float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)) / razpon)
            m.per_output[o].nrmse = v
            per.append(v)
        if per:
            m.nrmse = float(np.mean(per))
    return m