"""Command-line generation, calibration, prediction and benchmarking."""

import argparse
from decimal import Context, Decimal, InvalidOperation
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import joblib
from threadpoolctl import threadpool_limits

from .config import DEFAULT_COVERAGES, TYPES
from .data_generator import MARKET_SCENARIOS, generate_market
from .data_loader import prepare, read_csv, split_issuers
from .evaluation import benchmark, write_predictions
from .pipeline import POINT_ESTIMATORS, Valuation, fit


def parse_alpha(value: str) -> Decimal:
    try:
        alpha = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("alpha must be a number strictly between zero and one") from error
    if not alpha.is_finite() or not 0 < alpha < 1:
        raise argparse.ArgumentTypeError("alpha must be strictly between zero and one")
    return alpha


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="quantcal", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate a controlled synthetic market")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--truth-output", type=Path, help="Optional separate evaluation-only CSV")
    generate.add_argument("--scenario", choices=MARKET_SCENARIOS, default="original")
    bench = commands.add_parser("benchmark", help="Fit, evaluate and save reports")
    bench.add_argument("--output", type=Path, default=Path("results"))
    bench.add_argument("--regime-shift-bps", type=float, default=0.,
                       help="Apply a conditional stress to evaluation truth only")
    train = commands.add_parser("train", help="Fit and calibrate a valuation artifact")
    train.add_argument("--input", type=Path, required=True)
    train.add_argument("--target", required=True, help="Column containing labels")
    train.add_argument("--target-type", required=True, choices=TYPES)
    train.add_argument("--target-reference", type=Path, help="Independent unlabeled target CSV")
    train.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    train.add_argument("--point-estimator", choices=POINT_ESTIMATORS, default="boosting")
    predict = commands.add_parser("predict", help="Apply a trusted local valuation artifact")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for command in (generate, bench, train):
        command.add_argument("--seed", type=int, default=42)
    for command in (generate, bench):
        command.add_argument("--size", type=int, default=6000)
    for command in (train, bench):
        levels = command.add_mutually_exclusive_group()
        levels.add_argument("--coverage", type=float, nargs="+")
        levels.add_argument("--alpha", type=parse_alpha, help="Miscoverage for a single level")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    if args.command == "generate":
        if args.truth_output and args.truth_output.resolve() == args.output.resolve():
            raise ValueError("Market and truth outputs must be separate files")
        market, truth = generate_market(args.size, args.seed, scenario=args.scenario)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        market.to_csv(args.output, index=False)
        if args.truth_output:
            args.truth_output.parent.mkdir(parents=True, exist_ok=True)
            truth.to_csv(args.truth_output, index=False)
        print(f"Wrote {len(market)} market rows to {args.output}")
        return
    if args.command == "predict":
        valuation = joblib.load(args.model)
        if not isinstance(valuation, Valuation):
            raise ValueError("Expected a QuantCal valuation artifact")
        market = prepare(read_csv(args.input))
        write_predictions(valuation.predict(market, include_point_diagnostics=True), args.output)
        print(f"Wrote predictions for {len(market.frame)} bonds to {args.output}")
        return
    coverages = ((float(Context(prec=40).subtract(Decimal(1), args.alpha)),)
                 if args.alpha is not None else tuple(args.coverage or DEFAULT_COVERAGES))
    if args.command == "benchmark":
        report = benchmark(args.size, args.seed, coverages, args.output, args.regime_shift_bps)
        timing = report["timing"]["end_to_end_seconds"]
        print(f"Evaluated {report['target_count']} target bonds in {timing:.2f}s")
        print(f"Saved metrics, predictions and plots to {args.output}")
        return
    market = prepare(read_csv(args.input), args.target, args.target_type)
    training, calibration = split_issuers(market, args.seed, benchmark=False)
    target = prepare(read_csv(args.target_reference)) if args.target_reference else None
    valuation = fit(training, calibration, coverages, args.seed, target, point_estimator=args.point_estimator)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.model.parent, delete=False) as temporary:
        destination = Path(temporary.name)
    try:
        joblib.dump(valuation, destination, compress=3)
        destination.replace(args.model)
    finally:
        destination.unlink(missing_ok=True)
    print(json.dumps({"model": str(args.model), "calibration_labels": valuation.calibration_count,
                      "point_estimator": valuation.point_estimator,
                      "weighted_available": valuation.density is not None}))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    try:
        with threadpool_limits(limits=1):
            run(args)
    except (ValueError, OSError) as error:
        print(f"quantcal: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
