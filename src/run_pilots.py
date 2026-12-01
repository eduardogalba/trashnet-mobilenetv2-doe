from __future__ import annotations

import argparse
from src.experiment import run_pilots


def main():
    parser = argparse.ArgumentParser(description="Run Milestone 2 pilot experiments")
    parser.add_argument("--pilots", default="/workspace/configs/pilots.yaml")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    results = run_pilots(args.pilots, continue_on_error=args.continue_on_error)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
