import argparse
import json
from pathlib import Path

import pandas as pd

from churn.data import write_sample
from churn.modeling import ROOT, ARTIFACT, train, save_bundle


def main():
    parser = argparse.ArgumentParser(description="Generate data or train churn models")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--output", type=Path, default=ROOT / "data" / "customers.csv")
    gen.add_argument("--rows", type=int, default=3000)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, default=ROOT / "data" / "customers.csv")
    fit.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    if args.command == "generate":
        write_sample(args.output, args.rows)
        print(f"Created {args.output}")
    else:
        bundle = train(pd.read_csv(args.data))
        save_bundle(bundle, args.output)
        print(json.dumps({k: v["metrics"] for k, v in bundle["models"].items()}, indent=2))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
