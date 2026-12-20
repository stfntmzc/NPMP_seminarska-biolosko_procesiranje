"""Zacasna preverba referencnih modelov (nadomesti jo bench/simulate.py)."""
import math, sys
from pathlib import Path
import yaml, tellurium as te

ROOT = Path(__file__).resolve().parent.parent

def run(name):
    spec = yaml.safe_load((ROOT / "tasks" / f"{name}.yaml").read_text(encoding="utf-8"))
    src = (ROOT / spec["canonical_solution"]).read_text(encoding="utf-8")
    sim = spec["simulation"]
    hi, lo = sim["input_high"], sim["input_low"]
    ins, outs = spec["inputs"], spec["outputs"]

    r = te.loada(src)
    meas = {o: [] for o in outs}
    for row in spec["truth_table"]:
        r.resetToOrigin()
        for i in ins:
            setattr(r, i, hi if row[i] else lo)
        res = r.simulate(0, sim["t_end"], sim["n_points"])
        for o in outs:
            meas[o].append(float(res[-1, res.colnames.index(f"[{o}]")]))

    ok = True
    print(f"\n=== {name} ===")
    for o in outs:
        vals = meas[o]
        exp = [row[o] for row in spec["truth_table"]]
        highs = [v for v, e in zip(vals, exp) if e]
        lows = [v for v, e in zip(vals, exp) if not e]
        thr = math.sqrt(min(vals) * max(vals)) if min(vals) > 0 else max(vals) / 2
        got = [1 if v > thr else 0 for v in vals]
        margin = (min(highs) / max(lows)) if highs and lows and max(lows) > 0 else float("inf")
        match = got == exp
        ok &= match and margin > 10
        print(f"  {o}: {[round(v,3) for v in vals]}")
        print(f"     pricakovano {exp}  izmerjeno {got}  ujemanje={match}  locljivost={margin:.1f}x")
    return ok

names = sys.argv[1:] or ["not", "and", "or", "xor"]
allok = all(run(n) for n in names)
print("\nSKUPAJ:", "VSE OK" if allok else "NAPAKA")
sys.exit(0 if allok else 1)
