#!/usr/bin/env python
"""Izvoz nabora nalog v obliko JSONL z natanko petimi ključi nabora HumanEval.

Vir resnice so datoteke tasks/*.yaml (berljive, komentirane, urejane ročno ali s
scripts/gen_tasks.py). Ta skripta iz njih zgradi benchmark.jsonl -- en zapis JSON
na vrstico, kot ga ima HumanEval (Chen et al., 2021; vir [51] v navodilih):

    task_id, prompt, entry_point, canonical_solution, test

Zakaj oboje: YAML je namenjen delu in pregledu (dovoljuje komentarje, večvrstično
besedilo, berljiv diff v gitu), JSONL pa izmenjavi -- naložiš ga z eno vrstico in
ga znajo brati standardna orodja za vrednotenje generiranja kode.

Dve odstopanji od izvirnika, ki ju je treba pošteno navesti v poročilu:

  * HumanEval ima v polju `test` izvedljivo kodo Python (funkcijo check() z
    asserti). Pri nas preverjanje zahteva simulacijo sistema ODE, zato je `test`
    deklarativna specifikacija (pravilnostna tabela oziroma zaporedje korakov,
    simulacijski parametri in zahtevana ločljivost), serializirana v JSON.
  * HumanEval ima v `entry_point` ime ene funkcije. Pri nas je vmesnik modela
    nabor zvrsti, zato je zapisan kot podpis oblike `xor(A, B) -> Y`.

Dodatna polja (name, difficulty, kind, prompt_lang) v izvozu namenoma niso --
nabor ostane združljiv s HumanEval, celotna metapodatka pa sta v YAML-ih.

Uporaba:
    .venv/bin/python scripts/export_jsonl.py            # zapiše benchmark.jsonl
    .venv/bin/python scripts/export_jsonl.py --check     # samo preveri, ne piše
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
OUT = ROOT / "benchmark.jsonl"

# Ključi, ki jih ima HumanEval.jsonl (preverjeno na openai/human-eval, 164 nalog).
HUMANEVAL_KEYS = ["task_id", "prompt", "entry_point", "canonical_solution", "test"]

# Zahtevana ločljivost med logično 0 in 1 pri digitalizaciji izhoda.
# Mora se ujemati z MIN_MARGIN v bench/metrics.py.
try:  # ko bench/metrics.py obstaja, je vir resnice tam
    sys.path.insert(0, str(ROOT))
    from bench.metrics import MIN_MARGIN  # type: ignore
except Exception:  # noqa: BLE001 -- modul še ni napisan
    MIN_MARGIN = 10.0

NAMESPACE = "NPMP"


def build_test_spec(spec: dict) -> dict:
    """Strojno preverljiv kriterij naloge (vloga polja `test` v HumanEval)."""
    test: dict = {
        "kind": spec["kind"],
        "inputs": list(spec["inputs"]),
        "outputs": list(spec["outputs"]),
        "simulation": dict(spec["simulation"]),
        # digitalizacija je relativna: prag je geometrijska sredina najmanjše in
        # največje izmerjene vrednosti izhoda, dodatno pa zahtevamo to ločljivost
        "min_margin": MIN_MARGIN,
    }
    if spec["kind"] == "sequential":
        test["sequence"] = [dict(step) for step in spec["sequence"]]
    else:
        test["truth_table"] = [dict(row) for row in spec["truth_table"]]
    return test


def build_record(spec: dict, warnings: list[str]) -> dict:
    task_id = spec["task_id"]

    solution_path = ROOT / spec["canonical_solution"]
    if not solution_path.exists():
        warnings.append(f"{task_id}: manjka {spec['canonical_solution']}")
        solution = ""
    else:
        solution = solution_path.read_text(encoding="utf-8")
        if not solution.strip():
            warnings.append(f"{task_id}: {spec['canonical_solution']} je prazna")

    signature = f"{task_id}({', '.join(spec['inputs'])}) -> {', '.join(spec['outputs'])}"

    return {
        "task_id": f"{NAMESPACE}/{task_id}",
        "prompt": spec["prompt"].strip(),
        "entry_point": signature,
        "canonical_solution": solution,
        "test": json.dumps(build_test_spec(spec), ensure_ascii=False, sort_keys=True),
    }


def load_specs() -> list[dict]:
    specs = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in TASKS.glob("*.yaml")]
    return sorted(specs, key=lambda s: (s["difficulty"], s["task_id"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="samo preveri, datoteke ne zapiši")
    ap.add_argument("--out", type=Path, default=OUT, help=f"izhodna datoteka (privzeto {OUT.name})")
    args = ap.parse_args()

    warnings: list[str] = []
    records = [build_record(spec, warnings) for spec in load_specs()]

    for rec in records:
        assert list(rec.keys()) == HUMANEVAL_KEYS, f"napačni ključi: {list(rec.keys())}"
        assert all(isinstance(v, str) for v in rec.values()), "vse vrednosti morajo biti nizi"

    if not args.check:
        with args.out.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"nalog: {len(records)}")
    print(f"ključi: {HUMANEVAL_KEYS}")
    for rec in records:
        test = json.loads(rec["test"])
        n = len(test.get("truth_table") or test.get("sequence") or [])
        kind = "korakov" if test["kind"] == "sequential" else "vrstic"
        sol = len(rec["canonical_solution"])
        print(f"  {rec['task_id']:18s} {n:3d} {kind:8s} referenčna rešitev: {sol:5d} znakov")

    if warnings:
        print("\nOPOZORILA:")
        for w in warnings:
            print(f"  ! {w}")
        print("  (zapisi so izvoženi, polje canonical_solution je prazno)")

    if not args.check:
        print(f"\nzapisano: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
