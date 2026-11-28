from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    command = [sys.executable, str(HERE / "run_experiments.py")]
    if args.quick:
        command.append("--quick")
    subprocess.run(command, cwd=HERE, check=True)
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(HERE / "tests"), "-v"],
        cwd=HERE,
        check=True,
    )
    if not args.quick:
        subprocess.run([sys.executable, str(HERE / "verify_results.py")], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
