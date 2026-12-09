"""The backup and restore scripts that ship in k8s/app/backup/storage-backup.yaml.

They live in a ConfigMap, so the tests read them out of the manifest itself: what is
tested is exactly what the CronJob and scripts/restore.sh run.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

MANIFEST = Path(__file__).parents[1] / "k8s" / "app" / "backup" / "storage-backup.yaml"
SCHEMA = "CREATE TABLE projections (id INTEGER PRIMARY KEY, player_id TEXT, week INTEGER)"


def script(name: str) -> str:
    """The block scalar `name: |` from the ConfigMap, de-indented."""
    lines = MANIFEST.read_text().splitlines()
    start = lines.index(f"  {name}: |") + 1
    body = []
    for line in lines[start:]:
        if line and not line.startswith("    "):
            break
        body.append(line[4:])
    return "\n".join(body)


def run(name: str, tmp: Path, *args: str) -> subprocess.CompletedProcess:
    path = tmp / name
    path.write_text(script(name))
    env = {**os.environ, "DB_PATH": str(tmp / "db.sqlite"), "BACKUP_DIR": str(tmp / "backups"),
           "BACKUP_KEEP": "3"}
    return subprocess.run([sys.executable, str(path), *args], env=env, capture_output=True,
                          text=True, check=False)


def make_db(tmp: Path, rows: int) -> Path:
    db = tmp / "db.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(SCHEMA)
        conn.executemany("INSERT INTO projections (player_id, week) VALUES (?, ?)",
                         [(f"p{i}", 8) for i in range(rows)])
    return db


def count(db: Path) -> int:
    with sqlite3.connect(db) as conn:
        return conn.execute("SELECT count(*) FROM projections").fetchone()[0]


def test_backup_writes_a_verified_copy(tmp_path):
    make_db(tmp_path, 5)
    result = run("backup.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "5 projections, integrity ok" in result.stdout
    copies = list((tmp_path / "backups").glob("gridiron-*.db"))
    assert len(copies) == 1 and count(copies[0]) == 5
    assert not list((tmp_path / "backups").glob("*.part"))


def test_backup_keeps_only_the_newest(tmp_path):
    make_db(tmp_path, 1)
    backups = tmp_path / "backups"
    backups.mkdir()
    for stamp in ("20260101T000000Z", "20260102T000000Z", "20260103T000000Z", "20260104T000000Z"):
        (backups / f"gridiron-{stamp}.db").write_bytes(b"")
    assert run("backup.py", tmp_path).returncode == 0
    kept = sorted(p.name for p in backups.glob("gridiron-*.db"))
    assert len(kept) == 3
    assert "gridiron-20260101T000000Z.db" not in kept  # the oldest go first


def test_backup_without_a_database_fails_loudly(tmp_path):
    result = run("backup.py", tmp_path)
    assert result.returncode != 0
    assert "does not exist yet" in result.stderr


def test_restore_brings_back_deleted_rows_and_keeps_what_it_replaced(tmp_path):
    db = make_db(tmp_path, 7)
    assert run("backup.py", tmp_path).returncode == 0
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM projections")
    assert count(db) == 0

    result = run("restore.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert count(db) == 7
    assert "database had 0 projections, now 7" in result.stdout
    safety = list((tmp_path / "backups").glob("prerestore-*.db"))
    assert len(safety) == 1 and count(safety[0]) == 0


def test_restore_refuses_a_corrupt_backup_and_changes_nothing(tmp_path):
    db = make_db(tmp_path, 4)
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "gridiron-20260101T000000Z.db").write_bytes(b"not a database" * 100)
    result = run("restore.py", tmp_path)
    assert result.returncode != 0
    assert count(db) == 4


@pytest.mark.parametrize("name", ["gridiron-missing.db"])
def test_restore_names_a_missing_backup(tmp_path, name):
    make_db(tmp_path, 1)
    result = run("restore.py", tmp_path, name)
    assert result.returncode != 0
    assert "backup not found" in result.stderr
