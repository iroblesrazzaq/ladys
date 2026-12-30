"""The code record must never name the commit of another project."""

import subprocess

from nlb2 import provenance


def test_git_state_belongs_to_the_package(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    package = tmp_path / "nlb2"
    package.mkdir()
    file = package / "__init__.py"
    file.write_text("")
    monkeypatch.setattr(provenance, "PACKAGE", package)
    git("init")
    (tmp_path / "other.txt").write_text("x")
    git("add", "other.txt")
    git("commit", "-m", "other project")
    record = provenance.code_provenance()
    assert record["git_commit"] is None and record["git_dirty"] is None

    git("add", ".")
    git("commit", "-m", "package")
    clean = provenance.code_provenance()
    assert len(clean["git_commit"]) == 40 and clean["git_dirty"] is False
    file.write_text("x = 1")
    changed = provenance.code_provenance()
    assert changed["git_dirty"] is True and changed["git_commit"] == clean["git_commit"]
    assert changed["source_sha256"] != clean["source_sha256"]


def test_git_is_optional(monkeypatch):
    monkeypatch.setenv("PATH", "")
    record = provenance.code_provenance()
    assert record["git_commit"] is None and record["source_sha256"]
