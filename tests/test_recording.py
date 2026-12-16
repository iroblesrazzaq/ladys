import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from nlb2_data.recording import open_recording


class TestRecording(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "recording.h5"

    def test_ibl(self):
        with h5py.File(self.path, "w") as f:
            f.create_group("session").attrs["id"] = "abc"
            f["units/id"] = [b"x", b"y", b"z"]
            f["spikes/timestamps"] = [0.0, 0.5, 0.5, 1.0, 1.5]
            f["spikes/unit_index"] = [0, 0, 1, 1, 2]
            f["trials/trial_index"] = [7]
            f["trials/start"] = [0.0]
            f["trials/end"] = [1.0]
            f["pretrain_val_domain/start"] = [0.0]
            f["pretrain_val_domain/end"] = [1.0]
        with open_recording(self.path) as r:
            self.assertEqual(r.id, "abc")
            self.assertEqual(r.domains, ("pretrain_val_domain",))
            np.testing.assert_array_equal(r.intervals(r.domains[0]), [[0], [1]])
            self.assertEqual(r.events("trials")[0][0], 7)
            w = r.spikes(0, 1)
            np.testing.assert_array_equal(w.unit_ids, ["x", "y", "z"])
            np.testing.assert_array_equal(w.counts(2), [[1, 0, 0], [1, 1, 0]])
            np.testing.assert_array_equal(
                r.spikes(0.5, 1).timestamps, w.slice(0.5, 1).timestamps
            )
            with self.assertRaises(ValueError):
                w.slice(0, 2)
        with (
            self.assertRaises(ValueError),
            open_recording(self.path, qc="allen_default"),
        ):
            pass

    def test_allen(self):
        with h5py.File(self.path, "w") as f:
            f["identifier"] = "42"
            f["units/id"] = [9, 3, 6]
            f["units/quality"] = [b"good", b"noise", b"good"]
            f["units/isi_violations"] = [0.1, 0.1, 0.1]
            f["units/amplitude_cutoff"] = [0.01, 0.01, 0.01]
            f["units/presence_ratio"] = [1.0, 1.0, 1.0]
            f["units/spike_times"] = [0.5, 1.0, 0.75, 0.0, 0.5]
            f["units/spike_times_index"] = [2, 3, 5]
            g = f.create_group("intervals/flashes_presentations")
            g["id"] = [19]
            g["start_time"] = [0.0]
            g["stop_time"] = [1.0]
        with open_recording(self.path) as r:
            self.assertEqual(r.spikes(0, 1).counts(1).sum(), 4)
            self.assertEqual(r.domains, ())
            with self.assertRaises(ValueError):
                r.events("trials")
        with open_recording(self.path, qc="allen_default") as r:
            w = r.spikes(0, 1)
            np.testing.assert_array_equal(w.unit_ids, [9, 6])
            np.testing.assert_array_equal(w.timestamps, [0, 0.5, 0.5])
            np.testing.assert_array_equal(w.unit_index, [1, 0, 1])
            np.testing.assert_array_equal(w.counts(2), [[0, 1], [1, 1]])
            np.testing.assert_array_equal(w.slice(0.1, 0.2).counts(1), [[0, 0]])
            np.testing.assert_array_equal(
                r.events("flashes_presentations"), [[19], [0], [1]]
            )
