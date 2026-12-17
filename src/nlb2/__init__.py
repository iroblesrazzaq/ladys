"""Benchmark scaffolding for latent neural dynamics models."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nlb2.config import ExperimentConfig as ExperimentConfig
    from nlb2.config import SelectionConfig as SelectionConfig
    from nlb2.config import load_experiment_config as load_experiment_config
    from nlb2.data import DataModule as DataModule
    from nlb2.experiment import Experiment as Experiment
    from nlb2.experiment import ExperimentReport as ExperimentReport
    from nlb2.experiment import ExperimentResult as ExperimentResult
    from nlb2.models.base import BaseDynamicsModel as BaseDynamicsModel
    from nlb2.models.base import BaseModelConfig as BaseModelConfig
    from nlb2.preprocessing import PreprocessingConfig as PreprocessingConfig
    from nlb2.preprocessing import PreprocessingStepConfig as PreprocessingStepConfig
    from nlb2.tuning import Study as Study
    from nlb2.tuning import StudyConfig as StudyConfig
    from nlb2.tuning import StudyResult as StudyResult
    from nlb2.tuning import load_study_config as load_study_config
    from nlb2.types import LossOutput as LossOutput
    from nlb2.types import ModelOutput as ModelOutput
    from nlb2.types import StepResult as StepResult

# Defer training imports so downloading recordings does not require Torch.
_EXPORTS = {
    "BaseDynamicsModel": "nlb2.models.base",
    "BaseModelConfig": "nlb2.models.base",
    "DataModule": "nlb2.data",
    "Experiment": "nlb2.experiment",
    "PreprocessingConfig": "nlb2.preprocessing",
    "PreprocessingStepConfig": "nlb2.preprocessing",
    "LossOutput": "nlb2.types",
    "ModelOutput": "nlb2.types",
    "StepResult": "nlb2.types",
    "ExperimentConfig": "nlb2.config",
    "ExperimentResult": "nlb2.experiment",
    "ExperimentReport": "nlb2.experiment",
    "SelectionConfig": "nlb2.config",
    "Study": "nlb2.tuning",
    "StudyConfig": "nlb2.tuning",
    "StudyResult": "nlb2.tuning",
    "load_study_config": "nlb2.tuning",
    "load_experiment_config": "nlb2.config",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
