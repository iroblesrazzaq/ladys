"""Regenerate partitions and ranks from session identities, without the recordings."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt

DATA = Path(__file__).resolve().parent
DEFAULT_SPLIT = DATA / "splits/allen_vcn_v2.yaml"
# Keep the existing example downloads first within their assigned partitions.
EXAMPLES = {"757216464", "dcceebe5-4589-44df-a1c1-9fa33e779727"}


class AllenSplit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["subject_disjoint"]
    stratify_by: list[Literal["session_type"]] = Field(max_length=1)
    fractions: tuple[float, float, float]
    seed: StrictInt
    holdout_seed: Optional[StrictInt] = None  # noqa: FA100 (Pydantic on Python 3.9)


def _allen_partitions(assets, subjects, recipe, order):
    strata = {}
    groups = {}
    for sid, protocol in assets.items():
        subject = subjects[sid]
        group = protocol if recipe.stratify_by else "all"
        if recipe.stratify_by and protocol not in {"bo", "fc"}:
            raise ValueError(f"Unknown Allen protocol for {subject}: {protocol}")
        if groups.setdefault(subject, group) != group:
            raise ValueError(f"Conflicting Allen protocols for {subject}")
        strata.setdefault(group, set()).add(subject)

    assignment = {}
    _, val, test = recipe.fractions
    for group, mice in strata.items():
        ordered = sorted(mice, key=order)
        n = len(ordered)
        n_val, n_test = round(n * val), round(n * test)
        n_train = n - n_val - n_test
        if min(n_train, n_val, n_test) < 1:
            raise ValueError(
                f"Insufficient subjects for the requested split in {group}"
            )
        held_out = ordered[n_train:]
        if recipe.holdout_seed is not None:
            held_out.sort(key=lambda mouse: order(mouse, recipe.holdout_seed))
        assignment.update(dict.fromkeys(ordered[:n_train], "train"))
        assignment.update(dict.fromkeys(held_out[:n_val], "val"))
        assignment.update(dict.fromkeys(held_out[n_val:], "test"))
    return {sid: assignment[subjects[sid]] for sid in assets}


def partition(dataset, assets, subjects, seed, recipe):
    def order(key, salt=seed):
        return hashlib.sha256(f"{dataset}:{salt}:{key}".encode()).digest()

    if dataset == "allen_vcn":
        splits = _allen_partitions(assets, subjects, recipe, order)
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


def build(inventory, output, seed=None, fractions=None, allen_split=DEFAULT_SPLIT):
    recipe = AllenSplit.model_validate(yaml.safe_load(allen_split.read_text()))
    if fractions is not None:
        recipe = AllenSplit.model_validate(
            {**recipe.model_dump(), "fractions": fractions}
        )
    fractions = recipe.fractions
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
        # The Allen recipe must never change the published BWB subset ranks.
        default_seed = recipe.seed if dataset == "allen_vcn" else 42
        rank_seed = default_seed if seed is None else seed
        records.extend(partition(dataset, assets, subjects, rank_seed, recipe))
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "id", "subject", "partition", "rank"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory", type=Path, default=DATA / "sessions.csv")
    parser.add_argument("--allen-split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--seed", type=int, help="Override the ordering seed for both datasets"
    )
    parser.add_argument("--allen-fractions", type=float, nargs=3)
    args = parser.parse_args()
    build(
        args.inventory, args.output, args.seed, args.allen_fractions, args.allen_split
    )
