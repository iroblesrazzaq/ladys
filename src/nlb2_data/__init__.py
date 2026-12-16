"""Plan a reproducible subset of complete recordings without network access."""

import csv
import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
DATASETS = tuple(sorted(p.stem for p in (ROOT / "datasets").glob("*.yaml")))


class SelectionLoader(yaml.SafeLoader):
    """Reject duplicate keys before they can replace an earlier selection."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


class Download(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product: str
    directory: str = Field(pattern=r"^[A-Za-z0-9_-]+$")


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    download: Download
    subsets: dict[str, object] = Field(min_length=1)


def _assets(dataset):
    def read(filename):
        with (ROOT / filename).open() as stream:
            return [row for row in csv.DictReader(stream) if row["dataset"] == dataset]

    rows = read("catalog.csv")
    manifest = read("sessions.csv")
    by_id = {row["id"]: row for row in rows}
    if (
        not rows
        or len(rows) != len(by_id)
        or len(manifest) != len(rows)
        or set(by_id) != {s["id"] for s in manifest}
    ):
        raise ValueError(f"Missing or inconsistent recording catalog for {dataset}")
    seen = {}
    for entry in manifest:
        partition = entry["partition"]
        subject = entry["subject"]
        if not subject or seen.setdefault(subject, partition) != partition:
            raise ValueError(f"Invalid subject partition for {subject}")
        asset = by_id[entry["id"]]
        if dataset == "ibl_bwb" and partition != asset["group"]:
            raise ValueError("BWB partition differs from published assignment")
        asset.update(partition=partition, rank=int(entry["rank"]))
    return rows


def _select(rows, spec):
    if spec == "all" or (
        isinstance(spec, dict) and len(spec) == 1 and spec.get("all") is True
    ):
        return rows
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Expected ids, group, partition counts, or all")
    if set(spec) == {"ids"}:
        ids = spec["ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) for i in ids)
        ):
            raise ValueError("Use a nonempty list of quoted recording IDs")
        lookup = {r["id"]: r for r in rows}
        if len(set(ids)) != len(ids) or set(ids) - lookup.keys():
            raise ValueError("Duplicate or unknown recording ID")
        return [lookup[i] for i in ids]
    if set(spec) == {"group"}:
        matches = [r for r in rows if r["group"] == spec["group"]]
        if not matches:
            raise ValueError(f"Empty group: {spec['group']}")
        return matches
    selected = []
    for part, n in spec.items():
        pool = sorted(
            (r for r in rows if r["partition"] == part), key=lambda r: r["rank"]
        )
        if type(n) is not int or not 0 < n <= len(pool):
            raise ValueError(f"Invalid count for {part}: {n} ({len(pool)} available)")
        selected.extend(pool[:n])
    return selected


def _summary(dataset, rows, budget):
    total = sum(int(r["bytes"]) for r in rows)
    if budget is not None and total > budget:
        raise ValueError(f"Selected {total:,} bytes exceeds cap of {budget:,}")
    return {
        "dataset": dataset,
        "product": rows[0]["product"],
        "recordings": len(rows),
        "bytes": total,
        "catalog_sha256": hashlib.sha256((ROOT / "catalog.csv").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(
            (ROOT / "sessions.csv").read_bytes()
        ).hexdigest(),
        "assets": rows,
    }


def resolve(dataset, selection, budget=None):
    return _summary(dataset, _select(_assets(dataset), selection), budget)


def plan(dataset, subset, *, config=None, max_bytes=None):
    """Resolve a named subset. The cap includes cache hits."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    path = Path(config) if config is not None else ROOT / "datasets" / f"{dataset}.yaml"
    raw = path.read_bytes()
    spec = Dataset.model_validate(yaml.load(raw, Loader=SelectionLoader))
    rows = _assets(dataset)
    if spec.name != dataset or {r["product"] for r in rows} != {spec.download.product}:
        raise ValueError(f"Config must match {dataset} and its catalog product")
    selections = {name: _select(rows, value) for name, value in spec.subsets.items()}
    if subset not in selections:
        raise ValueError(
            f"Unknown subset {subset}. Choose from {', '.join(selections)}"
        )
    previous = set()
    for name in ("tiny", "small", "full"):
        if name in selections:
            ids = {r["id"] for r in selections[name]}
            if not previous <= ids:
                raise ValueError("tiny, small and full must be nested")
            previous = ids
    result = _summary(dataset, selections[subset], max_bytes)
    result.update(
        subset=subset,
        directory=spec.download.directory,
        config_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return result
