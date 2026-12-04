"""Run the fixed QuantCal Phase 3 study without changing the default benchmark."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from numpy.random import SeedSequence
from threadpoolctl import threadpool_limits

from .config import DEFAULT_COVERAGES
from .evaluation import benchmark

STUDY_SEEDS = tuple(range(100, 120))
STUDY_SIZE = 6_000


def collect(output: Path, seeds: tuple[int, ...] = STUDY_SEEDS,
            size: int = STUDY_SIZE) -> list[dict]:
    reports = []
    for seed in seeds:
        # Consecutive data seeds must not reuse the preceding population's
        # default seed+1 split stream. Use a separate deterministic namespace.
        split_seed = int(SeedSequence(seed, spawn_key=(1,)).generate_state(1, dtype="uint64")[0])
        report = benchmark(size, seed, DEFAULT_COVERAGES, output / "seeds" / f"seed-{seed}",
                           split_seed=split_seed)
        disagreements = [
            (row["method"], row["nominal_coverage"], row["overall"]["coverage_event_disagreements"])
            for row in report["intervals"] if row["overall"]["coverage_event_disagreements"]
        ]
        if disagreements:
            raise RuntimeError(f"Seed {seed} has spread/price coverage mismatches: {disagreements}")
        reports.append(report)
        print(f"Seed {seed}: {report['target_count']} target bonds, zero coverage mismatches", flush=True)
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase3-multiseed"))
    args = parser.parse_args()
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    started = perf_counter()
    with threadpool_limits(limits=1):
        reports = collect(args.output)
    from .study_report import write_study

    summary = write_study(reports, args.output, started)
    print(f"Completed {len(reports)} seeds in {summary['wall_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
