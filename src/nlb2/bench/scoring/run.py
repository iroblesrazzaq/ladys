"""Run a baseline on a standard and save every score with its provenance."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from nlb2.data._catalog import catalog

from .. import lock
from ..session import prepare
from .baselines import BASELINES
from .evaluate import evaluate


def run(standard, baseline, output, sessions=None, device="cpu", cache=None):
    """Write ``run.json``, one JSON file for each session, then ``summary.json``. Return the summary.

    An interrupted run continues when the same command starts again. Finished sessions are
    kept if nothing in ``run.json`` changed.
    """
    lock.read(standard)  # Fail before the downloads.
    ids = list(sessions or standard.session_ids())
    record = {
        "standard": standard.label, "standard_sha256": standard.digest, "baseline": baseline,
        "complete": set(ids) == set(standard.session_ids()), "session_ids": ids,
        "software": {"nlb2": _code_version(), **{p: version(p) for p in ("torch", "torch_brain", "numpy")}},
        "device": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else str(device),
        "settings": standard.model_dump(mode="json"),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        if json.loads((output / "run.json").read_text()) != record:
            raise ValueError(f"{output} holds a different run. Compare its run.json, or choose a new directory")
    elif any(output.iterdir()):
        raise ValueError(f"{output} is not empty")
    _write(output / "run.json", record)

    def load(sid):
        session = prepare(standard, sid, cache=cache)
        return session, lock.verify(session)

    todo = [sid for sid in ids if not (output / f"{sid}.json").exists()]
    with ThreadPoolExecutor(1) as pool:  # Load the next session during the fit of the current one.
        pending = [pool.submit(load, sid) for sid in todo[:1]]
        for i, sid in enumerate(todo):
            session, status = pending.pop().result()
            if i + 1 < len(todo):
                pending.append(pool.submit(load, todo[i + 1]))
            scores = evaluate(session, BASELINES[baseline](session, device), device)
            files = catalog(standard.dataset).sessions[sid].files
            _write(output / f"{sid}.json", {
                "session_id": sid, "subject_id": str(session.data.source.subject_id), "lock": status,
                "units": len(session.data.units), "heldout_units": int(session.heldout.sum()), "scores": scores,
                "source_etags": [f.etag for f in files], "connector_version": session.data.source.connector_version,
            })
            shown = {k: v and round(v["test"], 4) for k, v in scores.items()}
            print(f"[{i + 1}/{len(todo)}] {sid} {shown}", flush=True)
    results = [json.loads((output / f"{sid}.json").read_text()) for sid in ids]
    summary = {k: v for k, v in record.items() if k not in ("settings", "session_ids")}
    summary |= {"sessions": len(ids), "scores": summarize([r["scores"] for r in results])}
    _write(output / "summary.json", summary)
    return summary


def _write(path, content):
    """Write in one step, so that an interruption never leaves half a file."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(content, indent=1) + "\n")
    part.replace(path)


def summarize(scores):
    """Return the mean over sessions, and the spread, of each target."""
    out = {}
    for name in scores[0]:
        values = np.array([s[name]["test"] for s in scores if s[name] is not None])
        metric = next((s[name]["metric"] for s in scores if s[name] is not None), None)
        out[name] = {"metric": metric, "sessions": len(values), "missing_sessions": len(scores) - len(values)}
        if len(values):
            out[name] |= {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "min": float(values.min()), "max": float(values.max()),
                "also": {
                    k: float(np.mean([s[name]["also"][k] for s in scores if s[name] is not None]))
                    for k in next(s[name]["also"] for s in scores if s[name] is not None)
                },
            }
    return out


def _code_version():
    """The git commit, or the package version without git, and a hash of the source.

    The hash separates two edits of the same commit, so a resumed run cannot mix them.
    """
    package = Path(__file__).resolve().parents[2]
    name = ""
    if (package.parents[1] / ".git").exists():
        command = ["git", "-C", str(package), "describe", "--always", "--dirty", "--abbrev=12"]
        try:
            name = subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()
        except OSError:  # Git is not installed.
            pass
    if name:
        name = f"git {name}"
    else:
        try:
            name = version("nlb2")
        except PackageNotFoundError:
            name = "not installed"
    digest = hashlib.sha256()
    for path in sorted([*package.glob("bench/**/*.py"), *package.glob("data/*.py")]):
        digest.update(path.read_bytes())
    return f"{name}, source {digest.hexdigest()[:12]}"
