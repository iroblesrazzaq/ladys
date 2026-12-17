"""Offline lookup of the public recordings included in an NLB2 release."""

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

from .transfer import S3File

CATALOGS = Path(__file__).with_name("catalogs")


@dataclass(frozen=True)
class Session:
    subject_id: str
    recorded_on: date
    protocol: str
    source_group: str
    file: S3File


@dataclass(frozen=True)
class Catalog:
    name: str
    sessions: Mapping[str, Session]

    def files(self, session_ids: Iterable[str]) -> list[S3File]:
        """Return files in the requested order, without accessing a cache or S3."""
        if isinstance(session_ids, str):
            raise TypeError("Pass a list of session IDs")
        ids = list(session_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate session IDs")
        try:
            return [self.sessions[sid].file for sid in ids]
        except KeyError as exc:
            raise ValueError(f"Unknown {self.name} session: {exc.args[0]}") from exc


def catalog(name: str) -> Catalog:
    """Load a frozen recording inventory by dataset name."""
    tables = {p.stem: p for p in CATALOGS.glob("*.csv")}
    if name not in tables:
        raise ValueError(f"Unknown catalog {name!r}. Choose from {sorted(tables)}")
    sessions = {}
    with tables[name].open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            sid = row["session_id"]
            if not sid or not row["subject_id"] or sid in sessions:
                raise ValueError(f"Missing or duplicate identity in {name}: {sid}")
            sessions[sid] = Session(
                row["subject_id"],
                date.fromisoformat(row["recorded_on"]),
                row["protocol"],
                row["source_group"],
                S3File(
                    row["bucket"],
                    row["key"],
                    int(row["size"]),
                    row["etag"],
                    row["directory"],
                ),
            )
    return Catalog(name, MappingProxyType(sessions))
