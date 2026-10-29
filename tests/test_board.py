"""Smoke test for the board (report/week.py had no tests at all — AUDIT.md coverage table)."""

from __future__ import annotations

import pytest

from gridiron.ingest import warehouse as wh
from gridiron.report import week


def test_board_builds_every_view_with_sidebar_and_drawer(tmp_path):
    con = wh.open_warehouse(read_only=True)
    try:
        row = con.execute("SELECT season, MAX(week) FROM features GROUP BY season ORDER BY season DESC LIMIT 1").fetchone()
        if row is None:
            pytest.skip("no features in the warehouse")
        try:
            out = week.build_report(int(row[0]), int(row[1]), con, tmp_path / "week.html",
                                    log_forward=False, fantasy=False)
        except FileNotFoundError:
            pytest.skip("no trained models on disk")
    finally:
        con.close()
    page = out.read_text()
    for view in ("dashboard", "team", "waivers", "projections", "probabilities", "news", "beneficiaries", "model"):
        assert f"id='v-{view}'" in page and f'href="#{view}"' in page, view
    assert "<template id='tpl-" in page            # player drawer content
    assert "class='side'" in page and "<script>" in page
    assert "http" not in page.split("<script>")[1].split("</script>")[0]  # no remote script
