"""Regenerate the vector figures for the 3f report from saved CSVs."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import argparse  # noqa: E402

from sddp_distributed.experiment import REPO_ROOT, load_config  # noqa: E402
from sddp_distributed.plotting import make_all  # noqa: E402


def _resolve_output(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def _resolve_config(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--figure-dir", type=Path, default=REPO_ROOT / "report" / "figures")
    args = parser.parse_args()

    config = load_config(_resolve_config(args.config))
    summary = args.summary or _resolve_output(config["outputs"]["summary"])
    traces = args.traces or _resolve_output(config["outputs"]["traces"])
    outputs = make_all(summary, traces, args.figure_dir)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
