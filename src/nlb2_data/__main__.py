"""Plan, fetch or verify a named subset of public neural recordings."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import DATASETS, plan
from .transfer import cache_root, fetch, verify


def add_arguments(parser):
    parser.add_argument("action", choices=("plan", "fetch", "verify"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument(
        "subset", help="Name in the dataset YAML, e.g. tiny, small or full"
    )
    parser.add_argument("--config", type=Path, help="Use a custom dataset YAML")
    parser.add_argument(
        "--cache", type=Path, help="Override NLB2_DATA_CACHE (default ~/.cache/nlb2)"
    )
    parser.add_argument(
        "--max-bytes", type=int, help="Cap on total selected size, including cache hits"
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Transient download retries per recording",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Fetch a verified replacement for corrupt recordings",
    )
    parser.set_defaults(handler=run)


def run(args):
    options = {"config": args.config, "max_bytes": args.max_bytes}
    try:
        if args.action != "fetch" and args.repair:
            raise ValueError("--repair is only available with fetch")
        if args.action == "plan":
            result = plan(args.dataset, args.subset, **options)
            result["cache"] = str(cache_root(args.cache) / result["directory"])
            print(json.dumps(result, indent=2))
        elif args.action == "verify":
            for path, hashes in verify(
                args.dataset, args.subset, cache=args.cache, **options
            ).items():
                print(f"OK  MD5 {hashes['md5']}  {path}")
        else:

            def progress(asset):
                print(
                    f"Checking {asset['id']} ({int(asset['bytes']):,} bytes)",
                    file=sys.stderr,
                    flush=True,
                )

            for path, transferred in fetch(
                args.dataset,
                args.subset,
                cache=args.cache,
                retries=args.retries,
                repair=args.repair,
                progress=progress,
                **options,
            ):
                print(f"{transferred:,} bytes transferred  {path}")
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f"nlb2 data: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="nlb2 data", description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
