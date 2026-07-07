from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from constraintml import ConstraintAudit, ConstraintExperiment
from constraintml.reports.constraint_card import constraint_card_markdown


def _cmd_audit(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.csv)
    if args.target and args.target in df.columns:
        y = df[args.target].to_numpy()
        X = df.drop(columns=[args.target])
    else:
        y = None
        X = df
    profile = ConstraintAudit(task=args.task).fit(X, y)
    text = constraint_card_markdown(profile)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.csv)
    if not args.target or args.target not in df.columns:
        raise SystemExit("benchmark requires --target with a column present in the CSV.")
    y = df[args.target].to_numpy()
    X = df.drop(columns=[args.target])
    model = RandomForestClassifier(n_estimators=100, random_state=args.random_state) if args.task == "classification" else RandomForestRegressor(n_estimators=100, random_state=args.random_state)
    result = ConstraintExperiment(
        task=args.task,
        n_repeats=args.n_repeats,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
        stress_tests=args.stress_tests.split(",") if args.stress_tests else None,
    ).run(X=X, y=y, candidate_model=model)
    out = Path(args.output_dir)
    result.write_outputs(out)
    print(f"Wrote ConstraintML reports to {out}")
    print(result.decision.to_markdown())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="constraintml", description="ConstraintML command line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Create a constraint card for a CSV dataset")
    audit.add_argument("csv", help="Path to CSV data")
    audit.add_argument("--target", default=None, help="Target column name")
    audit.add_argument("--task", default="classification", choices=["classification", "regression", "forecasting"])
    audit.add_argument("--output", default=None, help="Optional Markdown output path")
    audit.set_defaults(func=_cmd_audit)

    bench = sub.add_parser("benchmark", help="Run a simple end-to-end no-harm experiment")
    bench.add_argument("csv", help="Path to CSV data")
    bench.add_argument("--target", required=True, help="Target column name")
    bench.add_argument("--task", default="classification", choices=["classification", "regression"])
    bench.add_argument("--n-repeats", type=int, default=3)
    bench.add_argument("--n-bootstrap", type=int, default=300)
    bench.add_argument("--random-state", type=int, default=7)
    bench.add_argument("--stress-tests", default="scarcity,missingness,feature_noise")
    bench.add_argument("--output-dir", default="constraintml_outputs")
    bench.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
