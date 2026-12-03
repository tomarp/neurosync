#!/usr/bin/env python3
"""Run the shared NEUROSYNC processing: data/dataset -> data/processed.

Examples (from the repository root):

    python code/run_pipeline.py --list
    python code/run_pipeline.py                      # every step, in order
    python code/run_pipeline.py --step surveys       # one step
    python code/run_pipeline.py --from multimodal    # a step and everything after it
    python code/run_pipeline.py --dry-run            # print the commands only

Steps read the curated dataset in data/dataset/sessions and write to
data/processed/<step>/. Paper-specific analyses are run from each study folder,
for example `python studies/pbc_bae/run_analysis.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from workflow import PROCESSED, PROCESSING_STEPS, Context, DATASET, cleanup_cache, new_cache, run_steps, select


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="List the steps and exit.")
    p.add_argument("--step", action="append", help="Run only this step (repeatable).")
    p.add_argument("--from", dest="start", help="Run this step and all later steps.")
    p.add_argument("--sessions", type=Path, default=DATASET / "sessions", help="Session folders (default: data/dataset/sessions).")
    p.add_argument("--processed", type=Path, default=PROCESSED, help="Output folder (default: data/processed).")
    p.add_argument("--cache", type=Path, default=None, help="Working cache (default: a new temporary folder).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.list:
        for s in PROCESSING_STEPS:
            print(f"{s.name:18s} {s.description}  ->  data/processed/{s.check.split('/')[0]}/")
        return 0

    steps = select(PROCESSING_STEPS, args.step, args.start)
    ctx = Context(cache=new_cache(args.cache), sessions=args.sessions, processed=args.processed)
    code = run_steps(steps, args.processed, ctx,
                     restore_from=[(PROCESSING_STEPS, args.processed)],
                     log_dir=args.processed / "_run_logs", dry_run=args.dry_run)
    cleanup_cache(ctx.cache, args.cache)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
