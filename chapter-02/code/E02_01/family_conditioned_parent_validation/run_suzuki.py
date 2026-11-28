# -*- coding: utf-8 -*-
"""Reproduce the Suzuki case with the shared family-conditioned engine."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import RESULTS, dump_json
from run_experiments import run_family


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use three stability repeats.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "suzuki_only")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = run_family("Suzuki", output, 3 if args.quick else 20)
    dump_json(output / "suzuki_standalone_summary.json", summary)
    print(f"Suzuki results={output}")


if __name__ == "__main__":
    main()
