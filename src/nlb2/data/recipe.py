"""Resolve a download YAML against frozen metadata without touching the cache."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ._catalog import CATALOGS, catalog


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Never let a second "sessions: all" silently replace a small selection.
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


Count = Annotated[StrictInt, Field(gt=0)]
Size = Union[Count, Literal["all"]]
Selection = Union[Literal["tiny", "small", "full"], Size, list[str]]


class Defaults(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: StrictInt
    subsets: dict[str, Size]


class Download(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str
    sessions: Selection
    seed: Optional[StrictInt] = None  # noqa: FA100 (Pydantic on Python 3.9)


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    download: Download


def plan(path: Path):
    """Return explicit S3 files and a JSON-serializable record of the selection."""
    request = Recipe.model_validate(
        yaml.load(path.read_text(), Loader=_Loader)
    ).download
    table = catalog(request.dataset)
    selection = request.sessions
    seed = None
    if isinstance(selection, list):
        if not selection:
            raise ValueError("Select at least one session")
        ids = selection
    else:
        defaults = Path(__file__).with_name("default_subsets.yaml")
        config = Defaults.model_validate(
            yaml.load(defaults.read_text(), Loader=_Loader)
        )
        seed = config.seed if request.seed is None else request.seed
        ids = table.ordered_ids(seed)
        if selection in config.subsets:
            count = config.subsets[selection]
            if count != "all":
                ids = ids[:count]
        elif selection != "all":
            if selection > len(ids):
                raise ValueError(f"Requested {selection} sessions, {len(ids)} available")
            ids = ids[:selection]

    files = table.files(ids)
    return files, {
        "dataset": table.name,
        "bytes": sum(file.size for file in files),
        "catalog_sha256": hashlib.sha256(
            (CATALOGS / f"{table.name}.csv").read_bytes()
        ).hexdigest(),
        "seed": seed,
        "sessions": {
            sid: {
                "subject_id": table.sessions[sid].subject_id,
                "source_group": table.sessions[sid].source_group or None,
            }
            for sid in ids
        },
    }
