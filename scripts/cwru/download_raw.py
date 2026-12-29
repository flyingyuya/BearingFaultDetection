#!/usr/bin/env python3

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

EXPERIMENTS = ("12DriveEndFault", "12FanEndFault", "48DriveEndFault")
RPMS = ("1797", "1772", "1750", "1730")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download raw CWRU records for selected sensor locations and RPMs."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENTS,
        default=["12DriveEndFault"],
        metavar="EXPERIMENT",
        help="CWRU sensor-location groups to download (default: 12DriveEndFault).",
    )
    parser.add_argument(
        "--rpms",
        nargs="+",
        choices=RPMS,
        default=["1797"],
        metavar="RPM",
        help="Motor speeds to download (default: 1797).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "Datasets",
        help="Parent directory for the downloaded CWRU/ folder.",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=384,
        help="Legacy loader sequence length used while fetching records (default: 384).",
    )
    args = parser.parse_args(argv)
    if args.length <= 0:
        parser.error("--length must be a positive integer.")
    return args


def download_datasets(
    experiments: Sequence[str],
    rpms: Sequence[str],
    data_dir: Path,
    length: int,
    cwru_factory: Callable[..., object] | None = None,
) -> int:
    if cwru_factory is None:
        from cwru.cwru import CWRU

        cwru_factory = CWRU

    failures = 0
    for experiment in experiments:
        for rpm in rpms:
            print(f"\n{'=' * 60}")
            print(f"Downloading experiment: {experiment}, RPM: {rpm}")
            print(f"{'=' * 60}")

            try:
                cwru_factory(experiment, rpm, length, str(data_dir))
            except Exception as error:
                failures += 1
                print(
                    f"[ERROR] {experiment} RPM {rpm} download failed: "
                    f"{type(error).__name__}: {error}",
                    file=sys.stderr,
                )
            else:
                print(f"[OK] {experiment} RPM {rpm} download complete")

    if failures:
        print(f"\nCompleted with {failures} failed download job(s).", file=sys.stderr)
        return 1
    print("\nAll requested CWRU downloads completed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return download_datasets(
        args.experiments,
        args.rpms,
        args.data_dir,
        args.length,
    )


if __name__ == "__main__":
    raise SystemExit(main())
