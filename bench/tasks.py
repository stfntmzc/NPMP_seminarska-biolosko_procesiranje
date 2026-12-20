"""Nalaganje specifikacij nalog iz tasks/*.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"


@dataclass(frozen=True)
class Step:
    inputs: dict[str, float]     # koncentracije v nM
    bits: dict[str, int]         # logicne vrednosti vhodov
    expected: dict[str, int]     # pricakovane logicne vrednosti izhodov
    duration: float              # h
    label: str                   # npr. "011"


@dataclass(frozen=True)
class Task:
    task_id: str
    name: str
    difficulty: int
    kind: str
    prompt: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    canonical_solution: str
    simulation: dict[str, Any]
    steps: tuple[Step, ...]

    @property
    def reset_between_steps(self) -> bool:
        return self.kind == "combinational"

    @property
    def step_duration(self) -> float:
        if self.kind == "sequential":
            return float(self.simulation["step_t"])
        return float(self.simulation["t_end"])

    @property
    def n_points(self) -> int:
        return int(self.simulation.get("n_points", 200))

    @property
    def input_high(self) -> float:
        return float(self.simulation.get("input_high", 100.0))

    @property
    def input_low(self) -> float:
        return float(self.simulation.get("input_low", 0.0))

    @property
    def n_cells(self) -> int:
        return sum(len(s.expected) for s in self.steps)

    def reference_path(self) -> Path:
        return ROOT / self.canonical_solution

    def reference_text(self) -> str:
        return self.reference_path().read_text(encoding="utf-8")


def _build_steps(spec: dict) -> tuple[Step, ...]:
    sim = spec["simulation"]
    high = float(sim.get("input_high", 100.0))
    low = float(sim.get("input_low", 0.0))
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])

    if spec["kind"] == "sequential":
        rows, duration = spec["sequence"], float(sim["step_t"])
    else:
        rows, duration = spec["truth_table"], float(sim["t_end"])

    steps = []
    for row in rows:
        bits = {k: int(row[k]) for k in inputs}
        steps.append(Step(
            inputs={k: (high if bits[k] else low) for k in inputs},
            bits=bits,
            expected={k: int(row[k]) for k in outputs if k in row},
            duration=duration,
            label="".join(str(bits[k]) for k in inputs),
        ))
    return tuple(steps)


def load_task(path: Path | str) -> Task:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Task(
        task_id=spec["task_id"],
        name=spec["name"],
        difficulty=int(spec["difficulty"]),
        kind=spec["kind"],
        prompt=spec["prompt"].strip(),
        inputs=tuple(spec["inputs"]),
        outputs=tuple(spec["outputs"]),
        canonical_solution=spec["canonical_solution"],
        simulation=dict(spec["simulation"]),
        steps=_build_steps(spec),
    )


def load_all(directory: Path | str = TASKS_DIR) -> list[Task]:
    tasks = [load_task(p) for p in Path(directory).glob("*.yaml")]
    return sorted(tasks, key=lambda t: (t.difficulty, t.task_id))


def get_task(task_id: str, directory: Path | str = TASKS_DIR) -> Task:
    for t in load_all(directory):
        if t.task_id == task_id:
            return t
    raise KeyError(f"neznana naloga: {task_id}")