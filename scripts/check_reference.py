#!/usr/bin/env python
"""Preveri referencne resitve v reference/*.ant.

Vsako resitev prevede, simulira po protokolu njene naloge in primerja s
pravilnostno tabelo oziroma zaporedjem. Ce referencna resitev pade, je napaka
pri nas in ne pri jezikovnem modelu -- zato ta skripta tece pred vsakim
poskusom.

    python scripts/check_reference.py
    python scripts/check_reference.py --threshold geometric   # primerjava pravil
    python scripts/check_reference.py --no-history            # brez preverbe zgodovine
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.metrics import THRESHOLD_RULES, evaluate  # noqa: E402
from bench.simulate import run_task  # noqa: E402
from bench.tasks import load_all  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", default="gap", choices=list(THRESHOLD_RULES))
    ap.add_argument("--no-history", action="store_true",
                    help="preskoci preverbo odvisnosti od zgodovine")
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()

    print(f"pravilo praga: {args.threshold}\n")
    glava = (f"{'naloga':<12}{'zvrsti':>7}{'reakcij':>8}{'korakov':>8}{'celic':>6}"
             f"{'tocnost':>9}{'rob/nM':>8}{'ustal.':>7}{'zgod.':>6}{'cas/s':>7}  status")
    print(glava)
    print("-" * len(glava))

    vse_ok = True
    for task in load_all():
        koda = task.reference_text()
        sim = run_task(koda, task, timeout=args.timeout)
        m = evaluate(sim, task, reference=sim, rule=args.threshold)

        # razsiritev: ali je izhod kombinacijskega vezja odvisen od prejsnjega koraka?
        zgodovina = "-"
        if not args.no_history and sim.ok and task.kind == "combinational":
            zvezno = run_task(koda, task, timeout=args.timeout, reset_between_steps=False)
            if zvezno.ok:
                razlike = [
                    abs(zvezno.final_value(o, i) - m.measured[i][o])
                    / max(m.per_output[o].vmax - m.per_output[o].vmin, 1.0)
                    for i, _ in enumerate(task.steps) for o in task.outputs
                ]
                zgodovina = "DA" if max(razlike) > 0.25 else "ne"

        ok = m.feasible and m.exact_match and zgodovina != "DA"
        vse_ok &= ok
        n_zvrsti = len(sim.model_info.get("floating", [])) + len(sim.model_info.get("boundary", []))
        n_reakcij = len(sim.model_info.get("reactions", []))
        status = "OK" if ok else f"PADEC ({m.error_kind or 'logika'})"
        print(f"{task.task_id:<12}{n_zvrsti:>7}{n_reakcij:>8}{len(task.steps):>8}{task.n_cells:>6}"
              f"{m.cell_accuracy:>8.0%}{m.margin:>8.1f}"
              f"{('da' if m.settled else 'NE'):>7}{zgodovina:>6}{sim.wall_time:>7.1f}  {status}")

        if m.feasible and not m.exact_match:
            for i, korak in enumerate(task.steps):
                slabo = {o: (m.predicted[i][o], e) for o, e in korak.expected.items()
                         if m.predicted[i][o] != e}
                if slabo:
                    opis = ", ".join(f"{o}={m.measured[i][o]:.1f} nM (brano {g}, pricakovano {e})"
                                     for o, (g, e) in slabo.items())
                    print(f"    korak {i + 1} [{korak.label}]: {opis}")
            if m.cell_accuracy >= 1.0 and not m.separation_ok:
                print(f"    vsi biti pravilni, a locljivost je samo {m.margin:.1f} nM")
        elif not m.feasible:
            print(f"    {str(m.error)[:300]}")

    print("-" * len(glava))
    print("VSE REFERENCNE RESITVE USTREZAJO" if vse_ok
          else "NEKATERE REFERENCNE RESITVE NE USTREZAJO")
    return 0 if vse_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
