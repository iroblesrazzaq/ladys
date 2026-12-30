"""Time a cached session in both modes, without training or forcing disk cache eviction."""

import argparse
import hashlib
from time import perf_counter

import numpy as np

from nlb2.bench import BenchmarkDataModule


def measure(args, in_memory):
    data = BenchmarkDataModule(args.standard, args.session, cache=args.cache, in_memory=in_memory,
                               batch_size=args.batch_size, num_workers=args.workers)
    start = perf_counter()
    data.setup()
    setup = perf_counter() - start
    loader = data.train_loader()
    stream = hashlib.sha256()
    times = []
    for _ in range(3):
        start = perf_counter()
        n = 0
        hashing = 0.
        for batch in loader:
            n += len(batch["start"])
            t = perf_counter()
            for key in ("start", "spikes", "heldout_spikes"):
                if key in batch:
                    stream.update(batch[key].numpy().tobytes())
            hashing += perf_counter() - t
        times.append(perf_counter() - start - hashing)
    print("RAM" if in_memory else "HDF5", f"setup {setup:.3f}s, {n} windows, epochs",
          np.round(times, 3), f"{n / np.median(times):.0f} windows/s excluding hashes", flush=True)
    return stream.digest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard")
    parser.add_argument("session")
    parser.add_argument("--cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    disk = measure(args, False)
    ram = measure(args, True)
    if disk != ram:
        raise ValueError("Window starts or counts differ between HDF5 and RAM")
    print("Identical training batches for all three epochs")
