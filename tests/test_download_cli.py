"""Offline coverage of YAML selection and the download command."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from nlb2.cli import main
from nlb2.data.recipe import plan

EXAMPLES = Path(__file__).resolve().parents[1] / "configs/download"


def run(path, *args):
    return main(["data", "download", "-c", str(path), *args])


@pytest.mark.parametrize(
    "dataset,small,total", [("allen_vcn", 10, 58), ("ibl_bwb", 12, 452)]
)
def test_subsets(tmp_path, dataset, small, total):
    path = tmp_path / "config.yaml"
    tiny_files, tiny = plan(EXAMPLES / f"{dataset}.yaml")
    assert len(tiny_files) == 1
    previous = tiny["sessions"]
    for name, size in [("small", small), ("all", total)]:
        path.write_text(f"download: {{dataset: {dataset}, sessions: {name}}}")
        files, summary = plan(path)
        assert len(files) == len(summary["sessions"]) == size
        assert previous.items() < summary["sessions"].items()
        previous = summary["sessions"]


def test_cli(tmp_path, monkeypatch, capsys):
    get = Mock(return_value=[tmp_path / "file"])
    monkeypatch.setattr("nlb2.cli.download", get)
    path = EXAMPLES / "ibl_bwb.yaml"
    assert run(path, "--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == 17_483_520
    get.assert_not_called()
    assert run(path, "--cache", str(tmp_path), "--repair") == 0
    get.assert_called_once_with(plan(path)[0], cache=tmp_path, repair=True)


def test_explicit_sessions_independent_of_split(tmp_path):
    path = tmp_path / "custom.yaml"
    request = {
        "download": {"dataset": "allen_vcn", "sessions": ["757216464", "715093703"]}
    }
    path.write_text(yaml.safe_dump(request))
    files, _ = plan(path)
    request["split"] = {
        "strategy": "subject_disjoint",
        "seed": 9,
        "fractions": [0.6, 0.2, 0.2],
    }
    path.write_text(yaml.safe_dump(request))
    assert plan(path)[0] == files


@pytest.mark.parametrize(
    "body",
    [
        "download: {dataset: allen_vcn}",
        "download: {dataset: allen_vcn, sessions: tiny, sessions: all}",
        "download: {dataset: allen_vcn, sessions: tiny, max_bytes: 4000000000}",
        "download: {dataset: allen_vcn, sessions: [unknown]}",
        "download: {dataset: allen_vcn, sessions: {train: true}}",
        "download: {dataset: allen_vcn, sessions: {test: 7}}",
        "download: {dataset: ibl_bwb, sessions: all, typo: 1}",
        "download: {dataset: ibl_bwb, sessions: []}",
        "download: {dataset: ibl_bwb, sessions: all}\nsplit: {strategy: chronological, fractions: [1,1,1]}",
        "download: {dataset: ibl_bwb, sessions: all}\nsplit: {strategy: published, fractions: [0.8,0.1,0.1]}",
    ],
)
def test_invalid_yaml_before_download(tmp_path, monkeypatch, body):
    get = Mock()
    monkeypatch.setattr("nlb2.cli.download", get)
    path = tmp_path / "invalid.yaml"
    path.write_text(body)
    assert run(path) == 2
    get.assert_not_called()


def test_custom_chronological_subset(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "download: {dataset: ibl_bwb, sessions: small}\nsplit: {strategy: chronological}"
    )
    _, report = plan(path)
    labels = list(report["sessions"].values())
    assert labels.count("train") == 8
    assert labels.count("val") == labels.count("test") == 1
