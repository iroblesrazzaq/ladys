"""Connectors turn the source files of one session into data that follows the contract.

To add a dataset, write a module with ``VERSION`` and ``load(paths, keep)`` and add it here.
``keep`` receives the data without spikes and returns a boolean mask over units, so that
only the needed spikes are read. Increase ``VERSION`` when the output changes.
"""

import sys
import time

from filelock import Timeout

from nlb2.data._catalog import catalog
from nlb2.data.transfer import download

from ..contract import check
from . import allen_vcn, falcon, ibl_bwb, nlb

CONNECTORS = {
    "allen_vcn": allen_vcn, "falcon_m1": falcon, "falcon_m2": falcon, "ibl_bwb": ibl_bwb, "nlb": nlb,
}


def load_session(dataset, session_id, keep=None, cache=None):
    """Download if needed, verify the source checksums, load and check one session."""
    if dataset not in CONNECTORS:
        raise ValueError(f"No connector for {dataset!r}. Choose from {sorted(CONNECTORS)}")
    from ..recordings import PERSISTED, recording_path

    if dataset in PERSISTED:
        import numpy as np
        from torch_brain.data import Data

        data = Data.load(recording_path(dataset, session_id, cache), lazy=False)
        if keep is not None:
            mask = keep(data)
            if not mask.all():
                data.units = data.units.select_by_mask(mask)
                data.spikes = data.spikes.select_by_mask(mask[data.spikes.unit_index])
                data.spikes.unit_index = (np.cumsum(mask) - 1)[data.spikes.unit_index]
        return check(data, unfiltered=keep is None)
    paths = _download(catalog(dataset).files([session_id]), cache)
    data = check(CONNECTORS[dataset].load(paths, keep))
    if data.source.session_id != session_id:
        raise ValueError(f"The file for {session_id} contains session {data.source.session_id}")
    return data


def _download(files, cache):
    """``download`` stops if another process has a lock. Parallel runs on one cache must wait."""
    waits = 0
    while True:
        try:
            return download(files, cache=cache)
        except Timeout as error:
            if waits == 0:
                print(f"Waiting for another process: {error}", file=sys.stderr, flush=True)
            waits += 1
            time.sleep(1)
