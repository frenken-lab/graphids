"""Prepare, verify, train and assess a shared-model comparison inside Slurm."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from graphids.comparison_assessment import assess, readiness
from graphids.comparison_reporting import summarize_replays, summarize_source
from graphids.comparison_uncertainty import analyze_assessments
from graphids.exp.comparison import METHODS, load_study, prepare, report_study
from graphids.exp.comparison_training import benchmark, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    for command in ("verify", "report", "train", "readiness", "assess", "benchmark"):
        p = sub.add_parser(command)
        p.add_argument("root", type=Path)
        if command == "benchmark":
            p.add_argument("--device", default="cuda")
        if command in ("train", "assess"):
            p.add_argument("--method", choices=METHODS, required=True)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--device", default="cpu")
        if command in ("readiness", "assess"):
            p.add_argument("--roster", type=Path, required=True)
            p.add_argument("--corpus-map", type=Path)
            p.add_argument(
                "--mode", choices=("frozen", "normal_calibrated"), required=True
            )
            p.add_argument("--axis", choices=("vehicle", "corpus"), required=True)
        if command == "assess":
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--execution-limits", type=Path)
    p = sub.add_parser("uncertainty")
    p.add_argument("root", type=Path)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--corpus-map", type=Path)
    for method in ("graph_mamba", "gru", "histogram"):
        p.add_argument(f"--{method.replace('_', '-')}", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("summary")
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("replay-summary")
    p.add_argument("root", type=Path)
    p.add_argument("--receipt", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run comparison commands inside a Slurm allocation")
    if args.command == "prepare":
        result = prepare(args.config.resolve(), args.output.resolve())
    elif args.command == "verify":
        load_study(args.root, verify_data=True)
        result = dict(status="verified")
    elif args.command == "train":
        result = train(args.root, args.method, args.seed, args.device)
    elif args.command == "benchmark":
        result = benchmark(args.root, args.device)
    elif args.command == "summary":
        result = summarize_source(args.root, args.output)
    elif args.command == "replay-summary":
        result = summarize_replays(args.root, args.receipt, args.output)
    elif args.command == "uncertainty":
        result = analyze_assessments(
            args.root,
            args.roster,
            args.protocol,
            {m: getattr(args, m) for m in ("graph_mamba", "gru", "histogram")},
            args.output,
            corpus_map=args.corpus_map,
        )
    elif args.command == "readiness":
        corpus = json.loads(args.corpus_map.read_text()) if args.corpus_map else None
        result, _ = readiness(args.root, args.roster, args.mode, args.axis, corpus)
    elif args.command == "assess":
        assess(
            args.root,
            args.method,
            args.seed,
            args.roster,
            args.output,
            args.mode,
            args.axis,
            args.corpus_map,
            args.device,
            execution_limits=args.execution_limits,
        )
        result = dict(status="complete")
    else:
        result = report_study(args.root)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("runs", "population", "caches", "inputs", "implementation")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
