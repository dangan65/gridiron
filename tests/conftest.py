"""Test isolation. Nothing in the suite may write to the real warehouse, derived data,
models, or reports, and nothing may touch the network unless explicitly opted in.

Why this exists: until 2026-10-15 ``make test`` rewrote the real
``data/derived/signals/2019.parquet`` and ``role_change_live.parquet`` on every run
(``test_build_signals_*`` called ``build_signals`` against the production directory),
and re-registered views in the real ``gridiron.duckdb``. The content happened to be
identical to float noise; that was luck, not design.

How: the writable locations in ``gridiron.paths`` honour environment overrides. They
are set here, at import time, *before* any ``gridiron`` module is imported, so every
``from gridiron.paths import X`` binding in the package sees the scratch location. The
real derived data is copied into the scratch directory first, so tests that read the
current signals/features still see real data. The raw nflverse cache is read in place
(read-only use); with the network blocked, a test that would have re-downloaded it
fails loudly instead.

A session-end guard then checks that the real directories are byte-for-byte untouched,
so a future test that bypasses this (e.g. by hard-coding a path) fails the run.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import tempfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_REAL_DATA = _REPO / "data"
_SCRATCH = Path(tempfile.mkdtemp(prefix="gridiron-tests-"))

_real_derived = _REAL_DATA / "derived"
_scratch_derived = _SCRATCH / "derived"
if _real_derived.exists():
    shutil.copytree(_real_derived, _scratch_derived, ignore=shutil.ignore_patterns("*.tmp"))
else:
    _scratch_derived.mkdir(parents=True)

os.environ["GRIDIRON_DERIVED_DIR"] = str(_scratch_derived)
os.environ["GRIDIRON_DUCKDB_PATH"] = str(_SCRATCH / "gridiron.duckdb")
os.environ["GRIDIRON_LOG_DIR"] = str(_SCRATCH / "logs")

# Locations that must be identical before and after the session.
_GUARDED = [
    _REAL_DATA / "derived",
    _REAL_DATA / "gridiron.duckdb",
    _REAL_DATA / "logs",
    _REPO / "models",
    _REPO / "reports",
]


def _fingerprint(paths: list[Path]) -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    for root in paths:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for f in files:
            h = hashlib.blake2b(f.read_bytes(), digest_size=16).hexdigest()
            out[str(f)] = (f.stat().st_size, h)
    return out


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="Run tests marked 'network' (real HTTP fetches). Off by default.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "network: test makes a real network request (opt-in via --run-network)")
    config._gridiron_fingerprint = _fingerprint(_GUARDED)  # type: ignore[attr-defined]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="network test — pass --run-network to run it")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


_real_connect = socket.socket.connect


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every outbound socket (including localhost, so a running Ollama cannot
    change a test's outcome) unless the test is marked ``network``."""
    if "network" in request.keywords:
        return

    def guarded(self, address):  # noqa: ANN001
        if self.family == socket.AF_UNIX:
            return _real_connect(self, address)
        raise ConnectionRefusedError(f"network blocked in tests (attempted {address!r}); mark the test 'network'")

    monkeypatch.setattr(socket.socket, "connect", guarded)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    before = getattr(session.config, "_gridiron_fingerprint", None)
    if before is None:
        return
    after = _fingerprint(_GUARDED)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    shutil.rmtree(_SCRATCH, ignore_errors=True)
    if changed:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = "test suite modified real project files:\n  " + "\n  ".join(changed)
        if reporter is not None:
            reporter.write_line(msg, red=True)
        else:
            print(msg)
