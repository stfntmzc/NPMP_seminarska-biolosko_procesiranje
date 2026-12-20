"""Zanka eksperimenta: modeli x naloge x nacini pozivanja x ponovitve.

Za vsako kombinacijo:
  1. sestavi poziv              (bench/prompts.py)
  2. poklice jezikovni model    (bench/llm.py)
  3. izlusci kodo Antimony      (bench/extract.py)
  4. staticno preveri model     (bench/lint.py)
  5. simulira po protokolu      (bench/simulate.py)
  6. izracuna metrike           (bench/metrics.py)
  7. pri nacinu `repair` ob neuspehu poslje povratno informacijo in ponovi

Izhod gre v runs/<ime_teka>/:
    config.json      nastavitve teka (ponovljivost)
    results.jsonl    ena vrstica na kombinacijo, vse metrike
    responses/       surovi odgovori modelov
    models/          izluscena koda Antimony
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .extract import Extraction, extract
from .lint import LintReport, lint
from .llm import Cache, Client, Response, make_client
from .metrics import Metrics, evaluate
from .prompts import MODES, build, feedback, repair_prompt
from .simulate import SimResult, run_task
from .tasks import ROOT, Task, get_task, load_all


@dataclass
class Attempt:
    index: int
    response: Response
    extraction: Extraction
    lint: LintReport
    metrics: Metrics
    history_sensitive: bool | None = None

    @property
    def solved(self) -> bool:
        return self.metrics.feasible and self.metrics.exact_match and not self.history_sensitive

    @property
    def rank(self) -> tuple:
        """Za izbiro najboljsega poskusa; skupne ocene z utezmi namenoma se ni."""
        m = self.metrics
        return (self.solved, m.cell_accuracy,
                m.margin if m.margin == m.margin else -1e9, self.lint.score)

    def to_dict(self) -> dict:
        return {"index": self.index, "solved": self.solved,
                "history_sensitive": self.history_sensitive,
                "llm": self.response.to_dict(),
                "extraction": {"ok": self.extraction.ok, "fence": self.extraction.fence,
                               "n_blocks": self.extraction.n_blocks,
                               "follows_format": self.extraction.follows_format,
                               "note": self.extraction.note,
                               "chars": len(self.extraction.code)},
                "lint": self.lint.to_dict(),
                "metrics": self.metrics.to_dict()}


@dataclass
class Record:
    model: str
    task_id: str
    mode: str
    variant: int
    attempts: list[Attempt] = field(default_factory=list)
    wall_time: float = 0.0

    @property
    def final(self) -> Attempt:
        return self.attempts[-1]

    @property
    def best(self) -> Attempt:
        return max(self.attempts, key=lambda a: a.rank)

    @property
    def attempts_to_success(self) -> int | None:
        for a in self.attempts:
            if a.solved:
                return a.index + 1
        return None

    def to_dict(self) -> dict:
        return {"model": self.model, "task_id": self.task_id, "mode": self.mode,
                "variant": self.variant, "n_attempts": len(self.attempts),
                "attempts_to_success": self.attempts_to_success,
                "solved": self.attempts_to_success is not None,
                "wall_time": round(self.wall_time, 2),
                "final": self.final.to_dict(), "best": self.best.to_dict(),
                "attempts": [a.to_dict() for a in self.attempts]}


# ---------------------------------------------------------------------
_REF: dict[str, SimResult] = {}


def reference_run(task: Task, timeout: float = 300.0) -> SimResult:
    """Referencna simulacija; vsako nalogo simuliramo samo enkrat na tek."""
    if task.task_id not in _REF:
        _REF[task.task_id] = run_task(task.reference_text(), task, timeout=timeout)
    return _REF[task.task_id]


def evaluate_answer(text: str, task: Task, reference: SimResult | None = None,
                    timeout: float = 180.0, rule: str = "gap",
                    check_history: bool = True
                    ) -> tuple[Extraction, LintReport, Metrics, bool | None]:
    """Od surovega odgovora do metrik. Uporabno tudi samostojno."""
    ex = extract(text)
    if not ex.ok:
        m = Metrics(task_id=task.task_id, error_kind="no_code", error=ex.note,
                    n_cells=task.n_cells)
        return ex, LintReport(errors=[ex.note or "ni kode"]), m, None

    sim = run_task(ex.code, task, timeout=timeout)
    rep = lint(ex.code, task, sim)
    m = evaluate(sim, task, reference=reference, rule=rule)

    # razsiritev: ali je izhod kombinacijskega vezja odvisen od prejsnjega koraka?
    zgodovina = None
    if check_history and sim.ok and task.kind == "combinational":
        zvezno = run_task(ex.code, task, timeout=timeout, reset_between_steps=False)
        if zvezno.ok:
            razlike = [abs(zvezno.final_value(o, i) - m.measured[i][o])
                       / max(m.per_output[o].vmax - m.per_output[o].vmin, 1.0)
                       for i, _ in enumerate(task.steps) for o in task.outputs]
            zgodovina = bool(max(razlike) > 0.25)
    return ex, rep, m, zgodovina


def run_one(client: Client, task: Task, mode: str, variant: int = 0,
            cache: Cache | None = None, max_repairs: int = 3, timeout: float = 180.0,
            rule: str = "gap", out_dir: Path | None = None, verbose: bool = True) -> Record:
    t0 = time.time()
    rec = Record(model=client.name, task_id=task.task_id, mode=mode, variant=variant)
    reference = reference_run(task)
    poziv = build(task, mode)
    sporocila: list[dict] = [{"role": "user", "content": poziv.user}]
    krogov = (max_repairs + 1) if mode == "repair" else 1

    for i in range(krogov):
        resp = client.complete(poziv.system, sporocila, cache=cache, variant=variant * 100 + i)
        if not resp.ok:
            m = Metrics(task_id=task.task_id, error_kind="llm",
                        error=resp.error or "prazen odgovor", n_cells=task.n_cells)
            rec.attempts.append(Attempt(i, resp, Extraction(), LintReport(), m))
            if verbose:
                print(f"      poskus {i + 1}: NAPAKA LLM: {resp.error}")
            break

        ex, rep, m, zgod = evaluate_answer(resp.text, task, reference, timeout=timeout,
                                           rule=rule)
        att = Attempt(i, resp, ex, rep, m, zgod)
        rec.attempts.append(att)

        if out_dir is not None:
            osnova = f"{task.task_id}__{client.name.replace(':', '_')}__{mode}__v{variant}__p{i}"
            (out_dir / "responses").mkdir(parents=True, exist_ok=True)
            (out_dir / "responses" / f"{osnova}.md").write_text(resp.text, encoding="utf-8")
            if ex.code:
                (out_dir / "models").mkdir(parents=True, exist_ok=True)
                (out_dir / "models" / f"{osnova}.ant").write_text(ex.code, encoding="utf-8")

        if verbose:
            print(f"      poskus {i + 1}: {m.summary()}")
        if att.solved:
            break
        if i < krogov - 1:
            sporocila = sporocila + [
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": repair_prompt(task, feedback(m, task), i + 1)},
            ]

    rec.wall_time = time.time() - t0
    return rec


def run_experiment(model_specs: Sequence[str], task_ids: Sequence[str] | None = None,
                   modes: Sequence[str] = MODES, repeats: int = 1,
                   out_dir: Path | str = "runs/run", use_cache: bool = True,
                   temperature: float = 0.7, max_tokens: int = 4000,
                   max_repairs: int = 3, timeout: float = 180.0, rule: str = "gap",
                   verbose: bool = True) -> list[Record]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = Cache(enabled=use_cache)
    naloge = [get_task(t) for t in task_ids] if task_ids else load_all()
    odjemalci = [make_client(s, temperature=temperature, max_tokens=max_tokens)
                 for s in model_specs]

    (out / "config.json").write_text(json.dumps(
        {"models": list(model_specs), "tasks": [t.task_id for t in naloge],
         "modes": list(modes), "repeats": repeats, "temperature": temperature,
         "max_tokens": max_tokens, "max_repairs": max_repairs, "threshold_rule": rule,
         "started": time.strftime("%Y-%m-%d %H:%M:%S")},
        indent=2, ensure_ascii=False), encoding="utf-8")

    zapisi: list[Record] = []
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for client in odjemalci:
            if verbose:
                print(f"\n=== {client.name} ===")
            for task in naloge:
                if verbose:
                    print(f"  {task.name} ({task.task_id})")
                for mode in modes:
                    if verbose:
                        print(f"    nacin: {mode}")
                    for v in range(repeats):
                        rec = run_one(client, task, mode, variant=v, cache=cache,
                                      max_repairs=max_repairs, timeout=timeout,
                                      rule=rule, out_dir=out, verbose=verbose)
                        zapisi.append(rec)
                        fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                        fh.flush()
    if verbose:
        print(f"\nrezultati: {out / 'results.jsonl'}")
    return zapisi