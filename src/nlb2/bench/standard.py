"""Read a benchmark standard from YAML."""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from nlb2.data._catalog import catalog
from nlb2.data.recipe import _Loader
from nlb2.data.splits import ordered_fractions

STANDARDS = Path(__file__).with_name("standards")
FILTER = re.compile(r"^(\w+) (==|>=|<=|>|<) (\S+)$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Units(_Strict):
    filters: tuple[str, ...] = ()
    # Drop every unit on a probe that is invalid during the intervals that the splits use.
    drop_failed_probes: bool = False

    @field_validator("filters")
    @classmethod
    def _readable(cls, filters):
        for text in filters:
            if not FILTER.match(text):
                raise ValueError(f"Write a unit filter as 'field operator value', not {text!r}")
        return filters


class Fractions(_Strict):
    train: StrictFloat
    val: StrictFloat
    test: StrictFloat

    @model_validator(mode="after")
    def _valid(self):
        ordered_fractions(self.model_dump())
        return self


class _Generated(_Strict):
    by: str
    fractions: Fractions = Fractions(train=0.4, val=0.2, test=0.4)
    gap_s: StrictFloat = Field(20.0, ge=0)


class Chronological(_Generated):
    rule: Literal["chronological", "blockwise"]


class Interleaved(_Generated):
    rule: Literal["interleaved"]
    chunk_s: StrictFloat = Field(300.0, gt=0)

    @model_validator(mode="after")
    def _room_for_data(self):
        if self.chunk_s <= self.gap_s:
            raise ValueError("chunk_s must exceed gap_s")
        return self


class Published(_Strict):
    rule: Literal["published"]
    by: str
    gap_s: Literal[0] = 0


class Windows(_Strict):
    within: str  # Name of the intervals that windows must lie in.
    length_s: float = Field(1.0, gt=0)
    bin_ms: float = Field(20.0, gt=0)

    @property
    def dt(self):
        return self.bin_ms / 1000

    @property
    def bins(self):
        return round(self.length_s / self.dt)

    @model_validator(mode="after")
    def _whole_bins(self):
        if abs(self.bins * self.dt - self.length_s) > 1e-9:
            raise ValueError("The window length must be a whole number of bins")
        return self


class Target(_Strict):
    """A signal or a label. With ``align`` it uses event windows, else the standard windows.

    A target says what to decode and when. It does not say how to score it.
    """

    signal: Optional[str] = None
    events: bool = False  # The signal holds events per second. Give the number of events per bin.
    label: Optional[str] = None  # intervals.field, for example trials.choice
    align: Optional[str] = None  # intervals.field, for example trials.feedback_time
    offset_s: float = 0.0  # Window start relative to the event.
    lag_s: Optional[float] = None  # Read the signal this long after each spike bin.
    required: bool = True  # False: skip sessions in which the signal does not exist.

    @model_validator(mode="after")
    def _consistent(self):
        if (self.signal is None) == (self.label is None):
            raise ValueError("A target needs either a signal or a label")
        if self.events and self.signal is None:
            raise ValueError("events needs a signal")
        if self.lag_s is not None and self.signal is None:
            raise ValueError("lag_s needs a signal")
        if self.label and (not self.align or self.label.split(".")[0] != self.align.split(".")[0]):
            raise ValueError("A label and its event must come from the same intervals")
        if self.align is None and self.offset_s:
            raise ValueError("offset_s needs align")
        for name in (self.label, self.align):
            if name and name.count(".") != 1:
                raise ValueError(f"Write {name!r} as intervals.field")
        return self


class Standard(_Strict):
    name: str
    task: Literal["co_smoothing", "decoding"]
    dataset: str
    sessions: Union[str, tuple[str, ...]] = "all"  # "all", a source group, or session IDs.
    units: Units = Units()
    split: Chronological | Interleaved | Published = Field(discriminator="rule")
    windows: Windows
    heldout_fraction: Optional[float] = Field(None, gt=0, lt=1)
    heldout_seed: StrictInt | None = None
    heldout_field: Optional[str] = None  # Boolean unit field with a published mask.
    targets: dict[str, Target] = {}

    @model_validator(mode="after")
    def _task_fields(self):
        masks = (self.heldout_fraction is not None) + (self.heldout_field is not None)
        if masks != (self.task == "co_smoothing"):
            raise ValueError("Set heldout_fraction or heldout_field for co_smoothing, and only for co_smoothing")
        if self.heldout_seed is not None and self.heldout_fraction is None:
            raise ValueError("heldout_seed requires heldout_fraction")
        if (self.task == "decoding") != bool(self.targets):
            raise ValueError("Set targets for decoding, and only for decoding")
        if not self.sessions:
            raise ValueError("Set at least one session")
        return self

    @property
    def digest(self):
        """Hash of the settings, so that a changed file cannot pass as the standard.

        Empty (None) values are not part of it. A new setting with the default None then keeps
        old hashes valid.
        """
        settings = self.model_dump(mode="json", exclude_none=True)
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    @property
    def is_official(self):
        """True if every setting equals the shipped standard with this name."""
        path = STANDARDS / f"{self.name}.yaml"
        return self.name in available_standards() and _read(path).digest == self.digest

    @property
    def label(self):
        return self.name if self.is_official else f"custom ({self.name})"

    def session_ids(self):
        table = catalog(self.dataset).sessions
        if self.sessions == "all":
            return sorted(table)
        if isinstance(self.sessions, str):
            ids = sorted(k for k, s in table.items() if s.source_group == self.sessions)
            if not ids:
                raise ValueError(f"No {self.dataset} session is in group {self.sessions!r}")
            return ids
        if unknown := set(self.sessions) - set(table):
            raise ValueError(f"Unknown {self.dataset} sessions: {sorted(unknown)}")
        return list(self.sessions)


def _read(path):
    return Standard.model_validate(yaml.load(Path(path).read_text(), Loader=_Loader))


def available_standards():
    return sorted(p.stem for p in STANDARDS.glob("*.yaml"))


def load_standard(name_or_path):
    """Load a shipped standard by name, or any YAML file by path."""
    if str(name_or_path) in available_standards():
        return _read(STANDARDS / f"{name_or_path}.yaml")
    if not Path(name_or_path).is_file():
        raise ValueError(f"Unknown standard {str(name_or_path)!r}. Choose from {available_standards()} or pass a YAML file")
    return _read(name_or_path)
