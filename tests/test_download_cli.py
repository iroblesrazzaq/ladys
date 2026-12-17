"""Offline coverage of YAML selection and the download command."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from nlb2.cli import main
from nlb2.data import catalog
from nlb2.data._catalog import Catalog
from nlb2.data.recipe import plan

EXAMPLES = Path(__file__).resolve().parents[1] / "configs/download"


def run(path, *args):
    return main(["data", "download", "-c", str(path), *args])


@pytest.mark.parametrize(
    "dataset,small,total", [("allen_vcn", 10, 58), ("ibl_bwb", 10, 452)]
)
def test_subsets(tmp_path, dataset, small, total):
    path = tmp_path / "config.yaml"
    tiny_files, tiny = plan(EXAMPLES / f"{dataset}.yaml")
    assert len(tiny_files) == 1
    previous = list(tiny["sessions"])
    for name, size in [("small", small), ("full", total)]:
        path.write_text(f"download: {{dataset: {dataset}, sessions: {name}}}")
        files, report = plan(path)
        ids = list(report["sessions"])
        assert len(files) == len(ids) == size
        assert ids[: len(previous)] == previous
        if name == "small":
            assert len({r["subject_id"] for r in report["sessions"].values()}) == small
        previous = ids
    path.write_text(f"download: {{dataset: {dataset}, sessions: all}}")
    assert plan(path)[0] == files


def test_presets_cap_at_catalog_size(tmp_path, monkeypatch):
    full = catalog("allen_vcn")
    ids = full.ordered_ids(42)[:3]
    small = Catalog(full.name, {sid: full.sessions[sid] for sid in ids})
    monkeypatch.setattr("nlb2.data.recipe.catalog", lambda name: small)
    path = tmp_path / "config.yaml"
    path.write_text("download: {dataset: allen_vcn, sessions: small}")
    assert list(plan(path)[1]["sessions"]) == ids
    path.write_text("download: {dataset: allen_vcn, sessions: 4}")
    with pytest.raises(ValueError, match="Requested 4 sessions, 3 available"):
        plan(path)


def test_cli(tmp_path, monkeypatch, capsys):
    get = Mock(return_value=[tmp_path / "file"])
    monkeypatch.setattr("nlb2.cli.download", get)
    path = EXAMPLES / "ibl_bwb.yaml"
    assert run(path, "--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == 235_794_449
    get.assert_not_called()
    assert run(path, "--cache", str(tmp_path), "--repair") == 0
    get.assert_called_once_with(plan(path)[0], cache=tmp_path, repair=True)


def test_explicit_sessions_keep_request_order(tmp_path):
    path = tmp_path / "custom.yaml"
    ids = ["757216464", "715093703"]
    path.write_text(
        yaml.safe_dump({"download": {"dataset": "allen_vcn", "sessions": ids}})
    )
    files, report = plan(path)
    assert files == catalog("allen_vcn").files(ids)
    assert list(report["sessions"]) == ids


def test_custom_count_and_seed_ignore_cache(tmp_path, monkeypatch):
    path = tmp_path / "custom.yaml"
    path.write_text("download: {dataset: ibl_bwb, sessions: 5, seed: 0}")
    cache = tmp_path / "cache"
    monkeypatch.setenv("NLB2_DATA_CACHE", str(cache))
    files, report = plan(path)
    assert not cache.exists()
    assert list(report["sessions"]) == catalog("ibl_bwb").ordered_ids(0)[:5]
    for f in files:
        target = cache / f.directory / f.key
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
        assert plan(path) == (files, report)


@pytest.mark.parametrize(
    "body",
    [
        "download: {dataset: allen_vcn}",
        "download: {dataset: allen_vcn, sessions: tiny, sessions: all}",
        "download: {dataset: allen_vcn, sessions: tiny, max_bytes: 4000000000}",
        "download: {dataset: allen_vcn, sessions: [unknown]}",
        "download: {dataset: allen_vcn, sessions: {train: 1}}",
        "download: {dataset: allen_vcn, sessions: 59}",
        "download: {dataset: ibl_bwb, sessions: []}",
        "download: {dataset: ibl_bwb, sessions: true}",
        "download: {dataset: ibl_bwb, sessions: 0}",
        "download: {dataset: ibl_bwb, sessions: small, seed: false}",
        "download: {dataset: ibl_bwb, sessions: all}\nsplit: {strategy: published}",
    ],
)
def test_invalid_yaml_before_download(tmp_path, monkeypatch, body):
    get = Mock()
    monkeypatch.setattr("nlb2.cli.download", get)
    path = tmp_path / "invalid.yaml"
    path.write_text(body)
    assert run(path) == 2
    get.assert_not_called()
