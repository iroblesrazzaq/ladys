"""``nlb2 bench``: list, check, lock and run benchmark standards."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from . import lock
from .session import prepare
from .standard import available_standards, load_standard


def add_commands(subparsers):
    bench = subparsers.add_parser("bench", help="work with benchmark standards")
    commands = bench.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="list the shipped standards").set_defaults(handler=_list)
    run = commands.add_parser("run", help="run a baseline and save its scores")
    run.add_argument("standard", help="name of a shipped standard, or a YAML file")
    run.add_argument("--baseline", required=True, choices=["smoothing", "stimulus"])
    run.add_argument("-o", "--output", required=True, help="directory for the scores; an interrupted run continues")
    run.add_argument("--sessions", nargs="+", help="session IDs (default: all sessions of the standard)")
    run.add_argument("--device", default="cpu", help="PyTorch device")
    run.add_argument("--cache", help="override NLB2_DATA_CACHE")
    run.set_defaults(handler=_run)
    for name, handler, text in (
        ("check", _check, "load sessions, check the contract and compare the splits with the lock file"),
        ("lock", _lock, "write the lock file of a shipped standard (maintainers only)"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("standard", help="name of a shipped standard, or a YAML file")
        if name == "check":
            command.add_argument("--sessions", nargs="+", help="session IDs (default: all sessions of the standard)")
        command.add_argument("--jobs", type=int, default=4, help="parallel processes")
        command.add_argument("--cache", help="override NLB2_DATA_CACHE")
        command.set_defaults(handler=handler)


def _list(args):
    for name in available_standards():
        standard = load_standard(name)
        print(f"{name}: {standard.task}, {standard.dataset}, {len(standard.session_ids())} sessions")
    return 0


def _run(args):
    from .scoring.run import run

    summary = run(load_standard(args.standard), args.baseline, args.output, args.sessions, args.device, args.cache)
    print(json.dumps(summary, indent=1))
    return 0


def _describe(standard, cache, session_id):
    return session_id, lock.describe(prepare(standard, session_id, cache=cache))


def _verify(standard, cache, session_id):
    try:
        return session_id, lock.verify(prepare(standard, session_id, cache=cache)), None
    except (ValueError, OSError) as error:
        return session_id, None, str(error)


def _check(args):
    standard = load_standard(args.standard)
    lock.read(standard)  # Fail before the downloads.
    ids = args.sessions or standard.session_ids()
    failed = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for sid, status, error in pool.map(partial(_verify, standard, args.cache), ids):
            failed += error is not None
            print(f"{sid}: {status or 'FAILED: ' + error}", flush=True)
    print(json.dumps({"standard": standard.label, "sessions": len(ids), "failed": failed}))
    return int(failed > 0)


def _lock(args):
    standard = load_standard(args.standard)
    if not standard.is_official:
        raise ValueError("Only a shipped standard can have a lock file")
    with ProcessPoolExecutor(args.jobs) as pool:
        lock.write(standard, dict(pool.map(partial(_describe, standard, args.cache), standard.session_ids())))
    print(lock.path(standard))
    return 0
