"""Varno izvajanje modelov Antimony: locen proces s casovno omejitvijo.

Jezikovni model zna napisati model, ki integratorju ne konvergira ali ga celo
sesuje. Zato vsakega pozenemo v svojem procesu: ce se zacikla, ga ubijemo in
zabelezimo kot napako posameznega poskusa, poskus pa tece naprej.

Vrste napak (error_kind):
    load        Antimony se ne prevede
    interface   model nima zahtevanih imen vhodov/izhodov
    simulation  integrator odpove, NaN, neskoncnost
    timeout     presezena casovna omejitev
    crash       proces se je sesul
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .tasks import Task

ROOT = Path(__file__).resolve().parent.parent
WORKER = Path(__file__).resolve().parent / "_worker.py"


@dataclass
class SimResult:
    ok: bool
    error: str | None = None
    error_kind: str | None = None
    time: np.ndarray | None = None
    data: dict[str, np.ndarray] = field(default_factory=dict)
    step_slices: list[tuple[int, int]] = field(default_factory=list)
    model_info: dict[str, list[str]] = field(default_factory=dict)
    parameter_values: dict[str, float] = field(default_factory=dict)
    consumed: list[str] = field(default_factory=list)
    stoich_ok: bool = False
    wall_time: float = 0.0

    def final_value(self, name: str, step: int) -> float:
        """Vrednost izhoda ob koncu koraka -- tako kot zahteva opis naloge."""
        _, i1 = self.step_slices[step]
        return float(self.data[name][i1 - 1])


def _run(request: dict, timeout: float) -> SimResult:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="npmp_") as td:
        wd = Path(td)
        (wd / "request.json").write_text(json.dumps(request), encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(WORKER), str(wd)],
                                  capture_output=True, timeout=timeout, cwd=str(ROOT))
        except subprocess.TimeoutExpired:
            return SimResult(False, f"simulacija ni koncala v {timeout:.0f} s",
                             "timeout", wall_time=time.time() - t0)

        meta_file = wd / "result.json"
        if not meta_file.exists():
            tail = (proc.stderr or b"").decode("utf-8", "replace")[-1500:]
            return SimResult(False, f"delovni proces brez rezultata: {tail}",
                             "crash", wall_time=time.time() - t0)

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        out = SimResult(
            ok=bool(meta.get("ok")),
            error=meta.get("error"),
            error_kind=meta.get("error_kind"),
            model_info=meta.get("model_info", {}),
            parameter_values=meta.get("parameter_values", {}),
            consumed=meta.get("consumed", []),
            stoich_ok=bool(meta.get("stoich_ok", False)),
            wall_time=time.time() - t0,
        )
        npz = wd / "result.npz"
        if out.ok and npz.exists():
            with np.load(npz) as z:
                out.time = z["time"]
                out.data = {k: z[k] for k in z.files if k != "time"}
            out.step_slices = [tuple(s) for s in meta.get("step_slices", [])]
        return out


def run_task(model_text: str, task: Task, timeout: float = 180.0,
             reset_between_steps: bool | None = None) -> SimResult:
    """Simuliraj model po protokolu naloge."""
    reset = task.reset_between_steps if reset_between_steps is None else reset_between_steps
    return _run({
        "model_text": model_text,
        "inputs": list(task.inputs),
        "outputs": list(task.outputs),
        "reset_between_steps": reset,
        "steps": [{"inputs": s.inputs, "duration": s.duration, "n_points": task.n_points}
                  for s in task.steps],
    }, timeout)