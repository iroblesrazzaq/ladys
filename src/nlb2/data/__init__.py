"""Public recording downloads and experiment data loaders."""

from typing import TYPE_CHECKING

from .transfer import IntegrityError, S3File, download, verify

if TYPE_CHECKING:
    from .loaders import (
        DATASET_CONFIGS,
        DataModule,
        available_datasets,
        build_dataset_config,
        make_dataset_splits,
    )

__all__ = [
    "DATASET_CONFIGS",
    "DataModule",
    "IntegrityError",
    "S3File",
    "available_datasets",
    "build_dataset_config",
    "download",
    "make_dataset_splits",
    "verify",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import loaders

    value = getattr(loaders, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
