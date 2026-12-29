"""Run the configured 3f SDDP experiments and write summary/trace CSVs."""

from __future__ import annotations

import os
from pathlib import Path
import sys

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import argparse  # noqa: E402

from sddp_distributed.experiment import (  # noqa: E402
    execute_config,
    load_config,
    write_results,
)


def _resolve_config(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+", metavar="RUN")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()

    config = load_config(_resolve_config(args.config))
    only = set(args.only) if args.only else None
    summary_rows, trace_rows, exact_objective = execute_config(
        config,
        only=only,
        seeds_override=args.seeds,
        serial_override=args.serial,
    )
    if not summary_rows:
        raise RuntimeError("no runs were executed")
    summary_path, trace_path = write_results(
        config,
        summary_rows,
        trace_rows,
        summary_path=args.summary_output,
        trace_path=args.trace_output,
    )
    print(f"exact optimal = {exact_objective:.12f}")
    print(f"summary -> {summary_path}")
    print(f"traces  -> {trace_path}")


if __name__ == "__main__":
    main()
