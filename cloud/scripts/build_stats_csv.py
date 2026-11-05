"""Builds the pinned stats snapshot that ships inside the preprocess image.

Deliverable 1, section 2.1: preprocess "looks up that player's recent games in a
small, pinned CSV of public nflverse weekly statistics (included in its container
image)". This script is how that CSV is produced, so the snapshot is reproducible
rather than a mystery file.

It reads the local DuckDB warehouse (filled by `make ingest`) and keeps only what
the cloud pipeline needs: regular-season games for skill positions (QB/RB/WR/TE)
in the seasons given, with the four stats the API projects.

Usage (from the repo root):
    uv run python cloud/scripts/build_stats_csv.py --seasons 2025,2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "gridiron.duckdb"
DEFAULT_OUT = REPO_ROOT / "cloud" / "services" / "preprocess" / "stats.csv"

SQL = """
SELECT
    player_id,
    player_display_name AS player_name,
    position,
    team,
    season,
    week,
    COALESCE(receptions, 0)       AS receptions,
    COALESCE(receiving_yards, 0)  AS rec_yds,
    COALESCE(rushing_yards, 0)    AS rush_yds,
    COALESCE(receiving_tds, 0) + COALESCE(rushing_tds, 0) AS td
FROM player_stats
WHERE season_type = 'REG'
  AND position IN ('QB', 'RB', 'WR', 'TE')
  AND season IN ({seasons})
ORDER BY player_id, season, week
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", default="2025,2026", help="comma-separated seasons")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    seasons = ",".join(str(int(s)) for s in args.seasons.split(","))
    con = duckdb.connect(str(args.db), read_only=True)
    rel = con.sql(SQL.format(seasons=seasons))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rel.write_csv(str(args.out))

    rows, players, last = con.sql(
        f"SELECT count(*), count(DISTINCT player_id), max(season * 100 + week) "
        f"FROM ({SQL.format(seasons=seasons)})"
    ).fetchone()
    print(f"wrote {args.out.relative_to(REPO_ROOT)}: {rows} games, {players} players, "
          f"latest season/week {last // 100}/{last % 100}")


if __name__ == "__main__":
    main()
