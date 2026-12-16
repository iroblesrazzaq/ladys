"""Regenerate partitions and ranks from session identities, without the recordings."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent
# Keep the existing example downloads first within their assigned partitions.
EXAMPLES = {"757216464", "dcceebe5-4589-44df-a1c1-9fa33e779727"}


def partition(dataset, assets, subjects, seed, fractions):
    def order(key):
        return hashlib.sha256(f"{dataset}:{seed}:{key}".encode()).digest()

    if dataset == "allen_vcn":
        unique = sorted({subjects[i] for i in assets}, key=order)
        n = len(unique)
        a, b = round(n * fractions[0]), round(n * (1 - fractions[2]))
        if not 0 < a < b < n:
            raise ValueError("Insufficient subjects for the requested split")
        assignment = {
            s: "train" if j < a else "val" if j < b else "test"
            for j, s in enumerate(unique)
        }
        splits = {sid: assignment[subjects[sid]] for sid in assets}
    elif dataset == "ibl_bwb":
        splits = assets  # The S3 groups are the published assignment.
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    groups = {}
    seen = {}
    for sid, split in splits.items():
        subject = subjects[sid]
        if not subject or seen.setdefault(subject, split) != split:
            raise ValueError(f"Missing or overlapping subject: {subject}")
        groups.setdefault(split, []).append(sid)
    for split, ids in sorted(groups.items()):
        ids.sort(key=lambda sid: (sid not in EXAMPLES, order(sid)))
        for rank, sid in enumerate(ids, 1):
            yield [dataset, sid, subjects[sid], split, rank]


def build(inventory, output, seed, fractions):
    if min(fractions) <= 0 or not math.isclose(sum(fractions), 1):
        raise ValueError("Expected three positive proportions summing to one")
    with (DATA / "catalog.csv").open() as stream:
        catalog = list(csv.DictReader(stream))
    with inventory.open() as stream:
        # Only these three columns are inputs. Ignore all previous splits and ranks.
        identities = list(csv.DictReader(stream))
    records = []
    for dataset in sorted({r["dataset"] for r in catalog}):
        assets = {r["id"]: r["group"] for r in catalog if r["dataset"] == dataset}
        rows = [r for r in identities if r["dataset"] == dataset]
        subjects = {r["id"]: r["subject"] for r in rows}
        if len(rows) != len(subjects) or subjects.keys() != assets.keys():
            raise ValueError(f"Inventory must cover {dataset} once per session")
        records.extend(partition(dataset, assets, subjects, seed, fractions))
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "id", "subject", "partition", "rank"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory", type=Path, default=DATA / "sessions.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allen-fractions", type=float, nargs=3, default=[0.8, 0.1, 0.1]
    )
    args = parser.parse_args()
    build(args.inventory, args.output, args.seed, args.allen_fractions)
