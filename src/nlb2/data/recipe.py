"""Resolve a download YAML against frozen metadata without touching the cache."""

import hashlib
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ._catalog import CATALOGS, catalog
from .splits import Count, Counts, SplitConfig, defaults, session_splits


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Never let a second "sessions: all" silently replace a small selection.
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


Selection = Union[Literal["tiny", "small", "full", "all"], list[str], Counts]


class Download(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str
    sessions: Selection
    max_bytes: Optional[Count] = None  # noqa: FA100 (Pydantic on Python 3.9)


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    download: Download
    split: Optional[SplitConfig] = Field(default=None, discriminator="strategy")  # noqa: FA100 (Pydantic on Python 3.9)


def _select(selection, groups, subsets):
    if isinstance(selection, list):
        return selection
    if isinstance(selection, str):
        if selection in ("all", "full"):
            return [sid for ids in groups.values() for sid in ids]
        selection = subsets[selection]
    ids = []
    for group, count in selection.items():
        pool = groups.get(group, [])
        if count > len(pool):
            raise ValueError(
                f"Requested {count} {group} sessions, {len(pool)} available"
            )
        ids.extend(pool[:count])
    return ids


def plan(path: Path):
    """Return explicit S3 files and a JSON-serializable record of the selection."""
    recipe = Recipe.model_validate(yaml.load(path.read_text(), Loader=_Loader))
    request = recipe.download
    table = catalog(request.dataset)
    config = defaults(table.name)
    split = recipe.split or config.split
    groups = session_splits(table, split)
    subsets = (
        config.published_subsets if split.strategy == "published" else config.subsets
    )
    ids = _select(request.sessions, groups, subsets)
    if not ids:
        raise ValueError("Select at least one session")
    files = table.files(ids)
    size = sum(file.size for file in files)
    if request.max_bytes is not None and size > request.max_bytes:
        raise ValueError(
            f"Selected {size:,} bytes exceed max_bytes={request.max_bytes:,}"
        )
    labels = {sid: group for group, pool in groups.items() for sid in pool}
    return files, {
        "dataset": table.name,
        "bytes": size,
        "catalog_sha256": hashlib.sha256(
            (CATALOGS / f"{table.name}.csv").read_bytes()
        ).hexdigest(),
        "split": split.model_dump(),
        "sessions": {sid: labels[sid] for sid in ids},
    }
