import hashlib
import unittest

import yaml

from nlb2_data import ROOT, SelectionLoader, plan, resolve


class Planner(unittest.TestCase):
    def test_catalog(self):
        for name, a, b, n, full_size, tiny_size in [
            ("ibl_bwb", "eval", "pretrain", 29, 141860656706, 17483520),
            ("allen_vcn", "bo", "fc", 32, 144965967784, 3039748856),
        ]:
            configs = yaml.safe_load((ROOT / "datasets" / f"{name}.yaml").read_text())
            plans = {k: plan(name, k) for k in configs["subsets"]}
            ids = {k: {r["id"] for r in plan["assets"]} for k, plan in plans.items()}
            self.assertEqual(len(ids[a]), n)
            self.assertTrue(ids[a].isdisjoint(ids[b]))
            self.assertEqual(ids[a] | ids[b], ids["full"])
            self.assertTrue(ids["tiny"] < ids["pretrain" if name == "ibl_bwb" else a])
            self.assertTrue(ids["tiny"] < ids["small"] < ids["full"])
            self.assertEqual(plans["full"]["bytes"], full_size)
            self.assertEqual(plans["tiny"]["bytes"], tiny_size)

    def test_closed(self):
        for bad in [
            {},
            {"ids": []},
            {"ids": ["x"]},
            {"group": "bad"},
            {"all": 1},
            {"group": "fc", "all": True},
            {"ids": ["757216464"] * 2},
            {"limit": 1},
        ]:
            with self.assertRaises(ValueError):
                resolve("allen_vcn", bad)

    def test_budget(self):
        spec = {"ids": ["757216464"]}
        with self.assertRaises(ValueError):
            resolve("allen_vcn", spec, 3039748855)
        self.assertEqual(
            resolve("allen_vcn", spec, 3039748856), resolve("allen_vcn", spec)
        )

    def test_repeated_selector(self):
        with self.assertRaisesRegex(ValueError, "Duplicate YAML"):
            yaml.load("tiny: {group: eval, group: pretrain}", Loader=SelectionLoader)


class Transfer(unittest.TestCase):
    def test_resume_cache_and_corruption(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from nlb2_data.transfer import _download

        etag = hashlib.md5(b"abcdef").hexdigest()
        asset = {"uri": "s3://test/key", "bytes": 6, "etag": etag}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("nlb2_data.transfer.urlopen") as get,
        ):
            root = Path(tmp)
            (root / f"key.{etag}.part").write_bytes(b"abc")
            response = io.BytesIO(b"def")
            response.status = 206
            response.headers = {
                "Content-Length": "3",
                "Content-Range": "bytes 3-5/6",
                "ETag": f'"{etag}"',
            }
            get.return_value = response
            path, n = _download(asset, root)
            self.assertEqual(n, 3)
            self.assertEqual(path.read_bytes(), b"abcdef")
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(_download(asset, root), (path, 0))
            path.write_bytes(b"123456")
            with self.assertRaises(ValueError):
                _download(asset, root)
            get.assert_called_once()

    def test_fail_before_request(self):
        from unittest.mock import patch

        from nlb2_data.transfer import fetch

        with patch("nlb2_data.transfer.urlopen") as get:
            for subset in ["full", "unknown"]:
                with self.assertRaises(ValueError):
                    fetch("ibl_bwb", subset, cache=".", max_bytes=1000)
            get.assert_not_called()
