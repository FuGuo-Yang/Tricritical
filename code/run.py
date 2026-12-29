#!/usr/bin/env python3
"""Recompute the Tricritical study from the field equations."""

import argparse
import json
import os
from pathlib import Path

# Each process solves an independent family with one BLAS thread.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from checks.independent import run_checks
from outputs.tables import write_tables
from workflow import compute_study


def serializable(value):
    """Convert a NumPy scalar or array to its JSON representation."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    """Select a calculation, solve from scratch and export the current results."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true",
                       help="Test analytic limits and independent coefficient projections.")
    modes.add_argument("--quick", action="store_true",
                       help="Test six equilibria at d = 0.002 on reduced entropy grids.")
    modes.add_argument("--verify", action="store_true",
                       help="Recompute all 35 points, both figures, curvature, branch and precision tests.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of worker processes for a study (default 4).")
    parser.add_argument("--output", type=Path,
                        help="Write results to this directory (default results/<mode>).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.check or args.verify) and not __debug__:
        parser.error("Run validation without Python optimization so assertions are active.")

    mode = "check" if args.check else "quick" if args.quick else "verify" if args.verify else "full"
    output = args.output or Path(__file__).resolve().parents[1] / "results" / mode
    output.mkdir(parents=True, exist_ok=True)
    print(f"Starting fresh {mode} calculation.", flush=True)
    if args.check:
        result = run_checks()
        report = output / "checks.json"
        message = "Independent checks passed"
    else:
        from outputs.plots import generate

        result = compute_study(quick=args.quick, workers=args.workers, verify=args.verify)
        tables = output / "tables"
        tables.mkdir(exist_ok=True)
        write_tables(result, tables)
        generate(result, output / "figures")
        report = output / "results.json"
        count = sum(len(family["rows"]) for family in result["families"])
        message = f"Completed {count} points in {result['seconds']:.1f} seconds"

    payload = json.dumps(result, default=serializable, indent=2, allow_nan=False)
    report.write_text(payload + "\n", encoding="utf-8")
    print(f"{message}. Report saved to {report}", flush=True)


if __name__ == "__main__":
    main()
