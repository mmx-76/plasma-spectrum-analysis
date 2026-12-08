#!/usr/bin/env python
"""Rebuild every result, figure and the HTML explorer with one command.

    python run_all.py                  # real data: download 49 GB, extract, analyse
    python run_all.py --sample 0.05    # real data, random 5 % of archive blocks (~2.5 GB)
    python run_all.py --synthetic      # offline synthetic stand-in (about a minute)

Stages run in order and skip work whose outputs already exist:
    download -> extract -> dataset -> lines -> pca -> predict -> figures -> explorer
Use ``--from-stage`` to recompute from a given stage onwards.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STAGES = ("download", "extract", "dataset", "lines", "pca", "predict", "figures", "explorer")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="use the synthetic stand-in data set")
    mode.add_argument("--sample", type=float, metavar="FRACTION",
                      help="download only this fraction of the archive's xz blocks (e.g. 0.05)")
    ap.add_argument("--data-dir", help="data directory (default ./data or $PLASMA_OES_DATA)")
    ap.add_argument("--out-dir", help="where results/, figures/ and docs/ go "
                                      "(default: the repo for the full run, <data>/<mode>/outputs otherwise)")
    ap.add_argument("--from-stage", choices=STAGES, help="recompute this stage and everything after it")
    ap.add_argument("--until", choices=STAGES, help="stop after this stage")
    ap.add_argument("--workers", type=int, help="processes for extraction (default: CPUs - 1, max 12)")
    ap.add_argument("--connections", type=int, default=8, help="parallel HTTP connections (default 8)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="recipe steps used for modelling (default 20000 real / all synthetic)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from plasma_oes import pipeline

    t0 = time.time()
    ctx = pipeline.Context.from_args(args, ROOT)
    ctx.log(f"mode={ctx.mode} data={ctx.paths.root} outputs={ctx.out_dir}")
    start = STAGES.index(args.from_stage) if args.from_stage else 0
    stop = STAGES.index(args.until) if args.until else len(STAGES) - 1
    for i, stage in enumerate(STAGES):
        if i > stop:
            break
        force = i >= start and args.from_stage is not None
        t = time.time()
        getattr(pipeline, f"stage_{stage}")(ctx, force=force)
        ctx.log(f"stage {stage} finished in {time.time() - t:,.0f} s")
    ctx.log(f"all done in {(time.time() - t0) / 60:.1f} min")
    (ctx.out_dir / "results").mkdir(parents=True, exist_ok=True)
    (ctx.out_dir / "results" / "run_info.json").write_text(json.dumps(ctx.run_info(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
