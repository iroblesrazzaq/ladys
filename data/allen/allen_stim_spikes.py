"""Spike counts inside each stimulus's blocks, per session, for exact per-stimulus benchmark sizes.

A block runs from its first onset to its last offset (the notebook's per-stimulus minutes).
Spontaneous is skipped: its intervals share one block label, so first-to-last would span the
session. Writes stim_spikes.parquet to --tables: session_id, stimulus, blocks, seconds,
qc_spikes (QC units, as in units.parquet), all_spikes.

    python allen_stim_spikes.py --data data --tables tables --workers 16
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def count(args):
    path, qc_ids, blocks = args
    sid = int(Path(path).stem.split('_')[1])
    with h5py.File(path, 'r') as f:
        U = f['units']
        idx = U['spike_times_index'][:]
        st = U['spike_times'][:]
        ids = U['id'][:]
    start = np.concatenate([[0], idx[:-1]])
    qc = np.isin(ids, qc_ids)
    t0, t1 = blocks.t0.to_numpy(), blocks.t1.to_numpy()
    qc_n = np.zeros(len(blocks), np.int64)
    all_n = np.zeros(len(blocks), np.int64)
    for i in range(len(ids)):
        t = st[start[i]:idx[i]]
        assert (np.diff(t) >= 0).all(), (sid, ids[i])  # searchsorted needs sorted spikes
        n = np.searchsorted(t, t1) - np.searchsorted(t, t0)
        all_n += n
        if qc[i]:
            qc_n += n
    b = blocks.assign(qc_spikes=qc_n, all_spikes=all_n, seconds=t1 - t0)
    g = b.groupby('stimulus').agg(blocks=('block', 'size'), seconds=('seconds', 'sum'),
                                  qc_spikes=('qc_spikes', 'sum'), all_spikes=('all_spikes', 'sum'))
    return g.reset_index().assign(session_id=sid).to_dict('records')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--tables', required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    tables = Path(args.tables)
    units = pd.read_parquet(tables / 'units.parquet')
    stimuli = pd.read_parquet(tables / 'stimuli.parquet')
    blocks = (stimuli.groupby(['session_id', 'stimulus', 'block'])
              .agg(t0=('start_time', 'min'), t1=('stop_time', 'max')).reset_index())
    blocks = blocks[blocks.stimulus != 'spontaneous']
    jobs = []
    for path in sorted(Path(args.data).glob('session_*/session_*.nwb')):
        sid = int(path.stem.split('_')[1])
        qc_ids = units[(units.session_id == sid) & units.qc].unit_id.to_numpy()
        jobs.append((path, qc_ids, blocks[blocks.session_id == sid]))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in ex.map(count, jobs) for r in rs]
    out = pd.DataFrame(rows)
    out.to_parquet(tables / 'stim_spikes.parquet')
    print(f'wrote {tables / "stim_spikes.parquet"}: {out.session_id.nunique()} sessions, {len(out)} rows, '
          f'{out.qc_spikes.sum():,} QC spikes')


if __name__ == '__main__':
    main()
