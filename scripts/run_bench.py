#!/usr/bin/env python
"""Zagon eksperimenta.

Primeri:

  # preizkus ogrodja brez kljucev API
  python scripts/run_bench.py --models mock:flaky mock:mediocre --repeats 2 --out runs/demo

  # pravi modeli (kljuci v .env ali v okolju)
  python scripts/run_bench.py --models anthropic:claude-sonnet-4-5 openai:gpt-4.1 \
      --modes base docs repair --repeats 3 --out runs/run1

  # lokalni model
  python scripts/run_bench.py --models ollama:llama3.1:8b --repeats 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.metrics import THRESHOLD_RULES  # noqa: E402
from bench.prompts import MODES  # noqa: E402
from bench.runner import run_experiment  # noqa: E402
from bench.tasks import load_all  # noqa: E402


def main() -> int:
    ids = [t.task_id for t in load_all()]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=ids, choices=ids)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--threshold", default="gap", choices=list(THRESHOLD_RULES))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    zapisi = run_experiment(model_specs=args.models, task_ids=args.tasks, modes=args.modes,
                            repeats=args.repeats, out_dir=args.out,
                            use_cache=not args.no_cache, temperature=args.temperature,
                            max_tokens=args.max_tokens, max_repairs=args.max_repairs,
                            timeout=args.timeout, rule=args.threshold,
                            verbose=not args.quiet)

    reseni = sum(1 for r in zapisi if r.attempts_to_success is not None)
    izvedljivi = sum(1 for r in zapisi if r.final.metrics.feasible)
    print(f"\nzagonov: {len(zapisi)}")
    print(f"izvedljivih (zadnji poskus): {izvedljivi} ({izvedljivi / max(1, len(zapisi)):.0%})")
    print(f"popolnoma pravilnih:         {reseni} ({reseni / max(1, len(zapisi)):.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())