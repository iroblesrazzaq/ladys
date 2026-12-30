"""Record which code and packages produced a result."""

import hashlib
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PACKAGES = ("nlb2", "torch", "torch_brain", "numpy", "h5py", "pydantic", "ray", "optuna")


def code_provenance():
    """Return the source hash, git state and package versions.

    The hash identifies the code when there is no git checkout. The git fields are None then.
    """
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    source = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".csv"}:
            source.update(path.relative_to(PACKAGE).as_posix().encode())
            source.update(path.read_bytes())
    commit = dirty = None
    # An installed copy can sit inside the checkout of another project. Do not record that commit.
    if _git("ls-files", "--error-unmatch", "__init__.py"):
        commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain", "--", ".")
        dirty = None if status is None else bool(status)
    return {"source_sha256": source.hexdigest(), "git_commit": commit, "git_dirty": dirty, "versions": versions}


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], cwd=PACKAGE, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
