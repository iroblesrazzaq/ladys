"""Exercise real cache files and simulated HTTP transfers without network access."""

import csv
import hashlib
import io
import json
from collections import Counter
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
import yaml
from filelock import FileLock, Timeout

from nlb2_data import ROOT, plan
from nlb2_data import transfer as t


def md5(data):
    return hashlib.md5(data, usedforsecurity=False)


def response(data, tag, start=0, size=6):
    stream = io.BytesIO(data)
    stream.status = 206 if start else 200
    stream.headers = {"ETag": f'"{tag}"', "Content-Length": str(size - start)}
    if start:
        stream.headers["Content-Range"] = f"bytes {start}-{size - 1}/{size}"
    return stream


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setattr(t, "PART_SIZE", 3)
    tag = md5(md5(b"abc").digest() + md5(b"def").digest()).hexdigest() + "-2"
    asset = {"uri": "s3://bucket/a", "bytes": "6", "etag": tag}
    get = Mock()
    monkeypatch.setattr(t, "urlopen", get)
    monkeypatch.setattr(t.time, "sleep", Mock())
    return asset, get, tag


def test_interrupted_then_automatic_resume(source, tmp_path):
    asset, get, tag = source
    get.side_effect = [response(b"abc", tag), response(b"def", tag, start=3)]
    path, n = t._download(asset, tmp_path)
    assert n == 6
    assert get.call_args.args[0].get_header("Range") == "bytes=3-"
    assert get.call_args.args[0].get_header("If-match") == f'"{tag}"'
    hashes = json.loads(t._receipt(path).read_text())
    assert hashes["md5"] == md5(b"abcdef").hexdigest()
    assert hashes["sha256"] == hashlib.sha256(b"abcdef").hexdigest()
    assert t._download(asset, tmp_path) == (path, 0)
    assert get.call_count == 2


def test_keyboard_interrupt_preserves_partial(source, tmp_path):
    asset, get, tag = source
    stream = response(b"abc", tag)
    stream.read = Mock(side_effect=[b"abc", KeyboardInterrupt])
    get.side_effect = [stream, response(b"def", tag, 3)]
    with pytest.raises(KeyboardInterrupt):
        t._download(asset, tmp_path)
    assert not (tmp_path / "a").exists()
    assert (tmp_path / f"a.{tag}.part").read_bytes() == b"abc"
    assert t._download(asset, tmp_path)[1] == 3


@pytest.mark.parametrize("partial", [b"abc", b"abcdef", b"xxxxxx", b"xxxxxxxx", b"xxx"])
def test_partial_recovery(source, tmp_path, partial):
    asset, get, tag = source
    path = tmp_path / f"a.{tag}.part"
    path.write_bytes(partial)
    get.side_effect = ([response(b"def", tag, 3)] if len(partial) == 3 else []) + [
        response(b"abcdef", tag)
    ]
    target, n = t._download(asset, tmp_path)
    assert target.read_bytes() == b"abcdef"
    assert not path.exists()
    assert n == {b"abc": 3, b"abcdef": 0, b"xxx": 9}.get(partial, 6)


@pytest.mark.parametrize("fault", ["status", "ETag", "Content-Range", "Content-Length"])
def test_bad_range_never_appended(source, tmp_path, fault):
    asset, get, tag = source
    partial = tmp_path / f"a.{tag}.part"
    partial.write_bytes(b"abc")
    reply = response(b"def", tag, 3)
    if fault == "status":
        reply.status = 200
    else:
        reply.headers[fault] = "invalid"
    get.return_value = reply
    with pytest.raises(t.IntegrityError, match="range"):
        t._download(asset, tmp_path)
    assert partial.read_bytes() == b"abc"
    assert not (tmp_path / "a").exists()


def test_repair_retains_old_file_until_replacement_verified(source, tmp_path):
    asset, get, tag = source
    old = tmp_path / "a"
    old.write_bytes(b"broken")
    with pytest.raises(t.IntegrityError, match="repair"):
        t._download(asset, tmp_path)
    get.assert_not_called()
    get.side_effect = [response(b"newbad", tag), response(b"abcdef", tag)]
    with pytest.raises(t.IntegrityError, match="checksum"):
        t._download(asset, tmp_path, repair=True)
    assert old.read_bytes() == b"broken"
    assert t._download(asset, tmp_path, repair=True)[0].read_bytes() == b"abcdef"


def test_receipt_interruption_and_corruption(source, tmp_path):
    asset, get, _ = source
    path = tmp_path / "a"
    path.write_bytes(b"abcdef")
    assert t._download(asset, tmp_path) == (path, 0)
    t._receipt(path).write_text("{")
    with pytest.raises(t.IntegrityError, match="receipt"):
        t._download(asset, tmp_path)
    get.assert_not_called()


@pytest.mark.parametrize("code,attempts", [(412, 1), (404, 1), (429, 3), (503, 3)])
def test_retry_budget(source, tmp_path, code, attempts):
    asset, get, _ = source
    get.side_effect = HTTPError("url", code, "error", {}, None)
    with pytest.raises(OSError):
        t._download(asset, tmp_path, retries=2)
    assert get.call_count == attempts


def test_concurrent_writer(source, tmp_path):
    asset, get, _ = source
    with FileLock(str(tmp_path / "a.lock")), pytest.raises(Timeout):
        t._download(asset, tmp_path)
    get.assert_not_called()


def test_offline_verify_reports_all_missing(source, tmp_path, monkeypatch):
    _, get, _ = source
    monkeypatch.setenv("NLB2_DATA_CACHE", str(tmp_path / "env"))
    assert t.cache_root() == tmp_path / "env"
    assert t.cache_root(tmp_path) == tmp_path
    with pytest.raises(t.IntegrityError) as exc:
        t.verify("allen_vcn", "small")
    assert str(exc.value).count("Missing recording") == 10
    assert not list(tmp_path.iterdir())
    get.assert_not_called()


@pytest.mark.parametrize(
    "dataset,parts,small",
    [
        (
            "allen_vcn",
            {"train": 46, "val": 6, "test": 6},
            {"train": 8, "val": 1, "test": 1},
        ),
        ("ibl_bwb", {"pretrain": 423, "eval": 29}, {"pretrain": 10, "eval": 2}),
    ],
)
def test_frozen_partitions(dataset, parts, small):
    with (ROOT / "sessions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    seen = {}
    for r in rows:
        assert seen.setdefault(r["subject"], r["partition"]) == r["partition"]
    for key, n in parts.items():
        assert sorted(int(r["rank"]) for r in rows if r["partition"] == key) == list(
            range(1, n + 1)
        )
    for subset, expected in (("full", parts), ("small", small)):
        assets = plan(dataset, subset)["assets"]
        assert Counter(a["partition"] for a in assets) == expected
        for a in assets:
            assert (
                int(a["etag"].split("-")[1]) == (int(a["bytes"]) - 1) // t.PART_SIZE + 1
            )


def test_custom_yaml(tmp_path):
    cfg = yaml.safe_load((ROOT / "datasets/allen_vcn.yaml").read_text())
    custom = tmp_path / "mine.yaml"
    ids = ["757216464", "771160300"]
    cfg["subsets"] = {"pair": {"ids": ids}}
    custom.write_text(yaml.safe_dump(cfg))
    assert [a["id"] for a in plan("allen_vcn", "pair", config=custom)["assets"]] == ids
    cfg["download"]["directory"] = "../x"
    custom.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        plan("allen_vcn", "pair", config=custom)


@pytest.mark.parametrize(
    "bad", [{"train": True}, {"typo": 1}, {"val": 7}, {"train": 0}, {"ids": ["no"]}]
)
def test_bad_subset_before_network(source, tmp_path, bad):
    _, get, _ = source
    cfg = yaml.safe_load((ROOT / "datasets/allen_vcn.yaml").read_text())
    cfg["subsets"] = {"oops": bad}
    custom = tmp_path / "bad.yaml"
    custom.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        t.fetch("allen_vcn", "oops", config=custom, cache=tmp_path)
    get.assert_not_called()


def test_cli_offline(tmp_path, capsys, source):
    from nlb2.cli import main

    _, get, _ = source
    assert main(["data", "plan", "ibl_bwb", "tiny", "--cache", str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["cache"] == str(tmp_path / "IBL_BWB")
    assert result["recordings"] == 1
    assert main(["data", "verify", "ibl_bwb", "tiny", "--cache", str(tmp_path)]) == 2
    assert "Missing recording" in capsys.readouterr().err
    assert main(["data", "fetch", "allen_vcn", "full", "--max-bytes", "1"]) == 2
    assert "exceeds cap" in capsys.readouterr().err
    get.assert_not_called()


def test_manifest_regeneration(tmp_path):
    import subprocess
    import sys

    rebuilt = tmp_path / "sessions.csv"
    script = ROOT / "build_manifest.py"
    subprocess.run([sys.executable, str(script), str(rebuilt)], check=True)
    assert rebuilt.read_bytes() == (ROOT / "sessions.csv").read_bytes()


def test_config_rejects_non_nested(tmp_path):
    cfg = yaml.safe_load((ROOT / "datasets/allen_vcn.yaml").read_text())
    cfg["subsets"]["tiny"] = {"test": 2}
    custom = tmp_path / "bad.yaml"
    custom.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="nested"):
        plan("allen_vcn", "tiny", config=custom)


def test_data_cli_starts_without_training_stack(tmp_path):
    """Exercise the installed entry point in a fresh interpreter with no cached imports."""
    import subprocess
    import sys

    script = """
import sys
from nlb2.cli import main

assert main(sys.argv[1:]) == 0
for name in ("torch", "gpytorch", "nlb2.models", "nlb2.experiment"):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "data",
            "plan",
            "ibl_bwb",
            "tiny",
            "--cache",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""
    assert json.loads(result.stdout)["recordings"] == 1


def test_allen_protocol_balance():
    assets = plan("allen_vcn", "full")["assets"]
    for part, bo, fc in [("train", 26, 20), ("val", 3, 3), ("test", 3, 3)]:
        counts = Counter(r["group"] for r in assets if r["partition"] == part)
        assert counts == {"bo": bo, "fc": fc}


def test_allen_v1_compatibility(tmp_path):
    from nlb2_data.build_manifest import build

    original = tmp_path / "original.csv"
    frozen = ROOT / "sessions.csv"
    build(frozen, original, allen_split=ROOT / "splits/allen_vcn_v1.yaml")
    # Exact provisional manifest at 9d5abd1, including all BWB ranks.
    assert hashlib.sha256(original.read_bytes()).hexdigest() == (
        "ee58a98c71ca61a1dd6d4d40f64efb36b4ad7901b9651cc7e9cfa84defa0be24"
    )
    with original.open() as f, frozen.open() as g:
        old = {r["id"]: r for r in csv.DictReader(f)}
        new = {r["id"]: r for r in csv.DictReader(g)}
    assert old.keys() == new.keys()
    for sid, row in old.items():
        if (
            row["dataset"] == "ibl_bwb"
            or row["partition"] == "train"
            or row["rank"] == "1"
        ):
            assert row == new[sid]
    assert (
        sum(row["partition"] != new[sid]["partition"] for sid, row in old.items()) == 4
    )


def test_allen_custom_split(tmp_path):
    from nlb2_data.build_manifest import DEFAULT_SPLIT, build

    spec = yaml.safe_load(DEFAULT_SPLIT.read_text())
    spec.update(seed=7, fractions=[0.6, 0.2, 0.2])
    cfg = tmp_path / "custom.yaml"
    cfg.write_text(yaml.safe_dump(spec))
    output = tmp_path / "custom.csv"
    build(ROOT / "sessions.csv", output, allen_split=cfg)
    with output.open() as f:
        rows = list(csv.DictReader(f))
    assert Counter(r["partition"] for r in rows if r["dataset"] == "allen_vcn") == {
        "train": 36,
        "val": 11,
        "test": 11,
    }
    with (ROOT / "sessions.csv").open() as f:
        assert [r for r in rows if r["dataset"] == "ibl_bwb"] == [
            r for r in csv.DictReader(f) if r["dataset"] == "ibl_bwb"
        ]
    spec["stratify_by"] = ["sex"]
    cfg.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="stratify_by"):
        build(ROOT / "sessions.csv", output, allen_split=cfg)
