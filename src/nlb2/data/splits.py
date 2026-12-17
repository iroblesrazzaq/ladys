"""Partition the full catalog before choosing any download subset."""

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
)

from ._catalog import Catalog


class Published(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["published"]
    seed: StrictInt = 42


class Fractions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)

    @field_validator("fractions")
    @classmethod
    def check_fractions(cls, values):
        if min(values) <= 0 or not math.isclose(sum(values), 1):
            raise ValueError("Expected three positive fractions summing to one")
        return values


class SubjectDisjoint(Fractions):
    strategy: Literal["subject_disjoint"]
    seed: StrictInt = 42
    holdout_seed: Optional[StrictInt] = None  # noqa: FA100 (Pydantic on Python 3.9)
    stratify_by: list[Literal["session_type"]] = Field(
        default_factory=list, max_length=1
    )


class Chronological(Fractions):
    strategy: Literal["chronological"]


SplitConfig = Union[Published, SubjectDisjoint, Chronological]
Count = Annotated[StrictInt, Field(gt=0)]
Counts = dict[str, Count]


class Defaults(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: SplitConfig = Field(discriminator="strategy")
    first: str
    subsets: dict[str, Counts]
    published_subsets: dict[str, Counts] = Field(default_factory=dict)


def defaults(name: str) -> Defaults:
    path = Path(__file__).with_name("default_splits.yaml")
    return Defaults.model_validate(yaml.safe_load(path.read_text())[name])


def _rank(name, seed, key):
    return hashlib.sha256(f"{name}:{seed}:{key}".encode()).digest()


def _by_subject(table, config):
    protocols = {}
    strata = defaultdict(set)
    for row in table.sessions.values():
        group = row.protocol if config.stratify_by else "all"
        if not group or protocols.setdefault(row.subject_id, group) != group:
            raise ValueError(
                f"Missing or conflicting session type for {row.subject_id}"
            )
        strata[group].add(row.subject_id)

    assignment = {}
    _, val, test = config.fractions
    for group, subjects in strata.items():
        ordered = sorted(subjects, key=lambda s: _rank(table.name, config.seed, s))
        n = len(ordered)
        v, t = round(n * val), round(n * test)
        if min(n - v - t, v, t) < 1:
            raise ValueError(f"Too few subjects for the requested split in {group}")
        held = ordered[-(v + t) :]
        if config.holdout_seed is not None:
            held.sort(key=lambda s: _rank(table.name, config.holdout_seed, s))
        assignment.update(dict.fromkeys(ordered[: n - v - t], "train"))
        assignment.update(dict.fromkeys(held[:v], "val"))
        assignment.update(dict.fromkeys(held[v:], "test"))
    return {sid: assignment[row.subject_id] for sid, row in table.sessions.items()}


def _chronological(table, config):
    by_subject = defaultdict(list)
    for sid, row in table.sessions.items():
        by_subject[row.subject_id].append((row.recorded_on, sid))
    groups = {"train": [], "val": [], "test": []}
    train, _, test = config.fractions
    for dates in by_subject.values():
        if len({d for d, _ in dates}) != len(dates):
            raise ValueError("Session dates must be distinct within each subject")
        ids = [sid for _, sid in sorted(dates)]
        a = max(1, round(len(ids) * train))
        b = max(a, round(len(ids) * (1 - test)))
        groups["train"].extend(ids[:a])
        groups["val"].extend(ids[a:b])
        groups["test"].extend(ids[b:])
    if not all(groups.values()):
        raise ValueError(
            "Too few repeated sessions to fill all chronological partitions"
        )
    return groups


def session_splits(
    table: Catalog,
    split: Optional[SplitConfig] = None,  # noqa: FA100 (Python 3.9)
) -> dict[str, list[str]]:
    """Return ranked session IDs for each partition without reading recordings."""
    recipe = defaults(table.name)
    split = split or recipe.split
    if isinstance(split, Chronological):
        return _chronological(table, split)
    if isinstance(split, Published):
        assignments = {sid: row.source_group for sid, row in table.sessions.items()}
    else:
        assignments = _by_subject(table, split)

    groups = defaultdict(list)
    subjects = {}
    for sid, group in assignments.items():
        subject = table.sessions[sid].subject_id
        if not group or subjects.setdefault(subject, group) != group:
            raise ValueError(f"Missing or overlapping subject partition for {subject}")
        groups[group].append(sid)
    for ids in groups.values():
        ids.sort(
            key=lambda sid: (sid != recipe.first, _rank(table.name, split.seed, sid))
        )
    return dict(groups)
