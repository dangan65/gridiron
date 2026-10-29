"""B2 — mapping news items to players, and B4's designation extraction.

Both are **live-only** by D-0006: there is no archive of historical news with honest
timestamps, so nothing here can be backtested and nothing here may feed a trained
feature. These tests pin the behaviour that keeps that boundary intact.
"""

from __future__ import annotations

import polars as pl
import pytest

from gridiron.signals import news_resolve as nr


ROSTER = pl.DataFrame({
    "gsis_id": ["00-1", "00-2", "00-3", "00-4"],
    "display_name": ["Amon-Ra St. Brown", "Justin Jefferson", "Josh Allen", "Jayden Reed"],
    "team": ["DET", "MIN", "BUF", "GB"],
    "position": ["WR", "WR", "QB", "WR"],
})


def test_exact_full_name_resolves():
    got = nr.resolve_items(
        pl.DataFrame({"title": ["Justin Jefferson expected to play Sunday"], "summary": [""]}),
        ROSTER,
    )
    assert got["gsis_id"].to_list() == ["00-2"]


def test_punctuation_and_case_are_tolerated():
    """'Amon-Ra St. Brown' appears in prose as 'Amon Ra St Brown', 'AMON-RA ST. BROWN'."""
    items = pl.DataFrame({
        "title": ["Amon Ra St Brown ruled out", "AMON-RA ST. BROWN returns to practice"],
        "summary": ["", ""],
    })
    assert nr.resolve_items(items, ROSTER)["gsis_id"].to_list() == ["00-1", "00-1"]


def test_unresolved_items_are_kept_not_dropped():
    """The contracts/lines.md precedent: a parser that silently discards what it cannot
    read hides exactly the unusual rows. Unmatched news keeps its row with a null id."""
    items = pl.DataFrame({
        "title": ["Some team signs an undrafted rookie nobody has heard of"],
        "summary": [""],
    })
    got = nr.resolve_items(items, ROSTER)
    assert got.height == 1
    assert got["gsis_id"].to_list() == [None]


def test_a_bare_last_name_does_not_resolve_on_its_own():
    """'Allen' is Josh Allen, Keenan Allen, Braelon Allen... Guessing would attach news
    to the wrong player, which is worse than attaching none."""
    items = pl.DataFrame({"title": ["Allen questionable for Sunday"], "summary": [""]})
    assert nr.resolve_items(items, ROSTER)["gsis_id"].to_list() == [None]


def test_last_name_resolves_when_the_team_disambiguates():
    items = pl.DataFrame({"title": ["Bills list Allen as questionable"], "summary": [""]})
    got = nr.resolve_items(items, ROSTER)
    assert got["gsis_id"].to_list() == ["00-3"]
    assert got["match_method"].to_list() == ["last_name_plus_team"]


# --- B4: designation extraction ------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Jayden Reed ruled OUT for Thursday night", "Out"),
        ("Jayden Reed will not play against Atlanta", "Out"),
        ("Jayden Reed is doubtful to suit up", "Doubtful"),
        ("Jayden Reed listed as questionable", "Questionable"),
        ("Jayden Reed had a big game Sunday", None),
        ("Jayden Reed expected to play", None),
    ],
)
def test_designation_extraction(text, expected):
    assert nr.extract_designation(text) == expected


def test_overrides_are_flagged_live_only_and_never_backtestable():
    """D-0006. A news-derived designation may inform a human reading the board. It may
    never inform a number presented as validated."""
    items = pl.DataFrame({
        "title": ["Jayden Reed ruled out for Thursday"],
        "summary": [""],
        "url": ["http://example/1"],
        "source": ["rotowire_nfl"],
        "published_at": [None],
    })
    ov = nr.build_overrides(items, ROSTER)
    assert ov.height == 1
    assert ov["designation"].to_list() == ["Out"]
    assert ov["backtestable"].to_list() == [False]
    assert ov["gsis_id"].to_list() == ["00-4"]


def test_no_override_without_a_resolved_player():
    items = pl.DataFrame({
        "title": ["An unnamed rookie is ruled out"],
        "summary": [""], "url": ["u"], "source": ["s"], "published_at": [None],
    })
    assert nr.build_overrides(items, ROSTER).height == 0


# --- regressions from real headlines --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # Both from the live archive. The first version of the "Out" pattern matched
        # `is out` and flagged this as a game designation; it is about competing for a
        # starting job.
        "Tua Tagovailoa remains out of practice on Thursday. At this point, it looks "
        "like Tua Tagovailoa is out of the running to start Atlanta's Week 2 matchup.",
        "He is out of the running for the starting job",
        "Coach says the veteran is out of favour",
    ],
)
def test_out_of_x_phrasing_is_not_a_designation(text):
    assert nr.extract_designation(text) is None


def test_practice_reports_are_not_game_designations():
    """D-0006: practice status is a different fact from game status. A Wednesday
    practice note must not appear on the board as though it were a Friday ruling."""
    assert nr.extract_designation("Jayden Reed missed practice on Wednesday") is None
    assert nr.extract_designation("Jayden Reed did not practice Thursday") is None


def test_genuine_out_phrasings_still_resolve():
    for text in (
        "Jayden Reed ruled out for Thursday night",
        "Jayden Reed is out for Sunday's game",
        "Jayden Reed listed as out on the final report",
        "Jayden Reed will not play",
    ):
        assert nr.extract_designation(text) == "Out", text


# --- report rendering -----------------------------------------------------------------


def test_no_link_coloured_element_is_unclickable():
    """Regression: the inline news marker shipped as a <span> styled link-blue. It
    looked clickable and was not, which is worse than leaving it unstyled — it invites
    a click that does nothing. Anything carrying the newsflag class must be an anchor
    with an href."""
    import re
    from pathlib import Path

    report = Path("reports/week.html")
    if not report.exists():
        pytest.skip("no generated report on disk")
    html_text = report.read_text()
    for m in re.finditer(r"<(\w+)([^>]*\bclass='newsflag'[^>]*)>", html_text):
        tag, attrs = m.group(1), m.group(2)
        assert tag == "a", f"newsflag rendered as <{tag}>, must be an anchor"
        assert "href=" in attrs, f"newsflag anchor has no href: {attrs}"


def test_every_news_anchor_has_a_matching_target():
    """A link to #news-<id> must land on an element with that id, or it is a dead link."""
    import re
    from pathlib import Path

    report = Path("reports/week.html")
    if not report.exists():
        pytest.skip("no generated report on disk")
    html_text = report.read_text()
    targets = set(re.findall(r"id='(news-[^']+)'", html_text))
    links = set(re.findall(r"href='#(news-[^']+)'", html_text))
    missing = links - targets
    assert not missing, f"news links with no matching anchor: {sorted(missing)[:5]}"


# --- per-player panel -----------------------------------------------------------------


def test_track_record_is_empty_when_no_oos_file_exists():
    """The panel must render without out-of-sample predictions on disk, not raise."""
    from pathlib import Path

    from gridiron.report import player_panel as pp

    assert pp.load_oos(Path("/nonexistent/oos.parquet")).height == 0
    assert "No graded weeks yet" in pp.render_track_record(pl.DataFrame())


def test_generated_summary_only_states_displayed_numbers():
    """Every clause must be traceable to a value on the panel. This pins the specific
    risk: a summary that cannot be checked against the table above it does not belong on
    the page, and an LLM writing the same sentence could invent a detail."""
    from gridiron.report import player_panel as pp

    row = {
        "display_name": "Test Player",
        "p_active": 0.97,
        "p_used_given_active": 0.85,
        "target_share_d3": 0.06,
        "carry_share_d3": None,
        "report_status": "Questionable",
    }
    out = pp.generate_summary(row, pl.DataFrame())
    assert "Test Player" in out
    assert "Expected to play and to be used" in out
    assert "trending up" in out
    assert "Questionable" in out
    assert "No graded weeks yet" in out


def test_summary_leads_with_availability_when_it_is_the_question():
    from gridiron.report import player_panel as pp

    row = {"display_name": "X", "p_active": 0.35, "p_used_given_active": 0.9}
    assert "Availability is the main question" in pp.generate_summary(row, pl.DataFrame())


def test_track_record_error_uses_actual_minus_projected():
    """Sign convention matters: a positive error must mean the player beat the
    projection, which is how a reader will read it."""
    from gridiron.report import player_panel as pp

    rec = pl.DataFrame({
        "target": ["receiving_yards"], "week": [1],
        "pred": [50.0], "actual": [70.0],
    })
    assert "+20.0" in pp.render_track_record(rec)


def test_oos_loader_raises_on_a_file_missing_required_columns(tmp_path):
    """Regression. The first version returned an empty frame when `player_id` was
    absent, and the board rendered 453 empty track-record tables with no error. A
    missing FILE is fine; a file missing columns must raise."""
    from gridiron.report import player_panel as pp

    bad = tmp_path / "oos.parquet"
    pl.DataFrame({"season": [2026], "week": [1], "cond_pred": [1.0], "actual": [2.0]}).write_parquet(bad)
    with pytest.raises(pp.OOSSchemaError) as exc:
        pp.load_oos(bad)
    assert "player_id" in str(exc.value)


def test_oos_loader_tolerates_a_missing_file(tmp_path):
    from gridiron.report import player_panel as pp

    assert pp.load_oos(tmp_path / "absent.parquet").height == 0


def test_track_record_excludes_unplayed_weeks():
    """Regression, and the worst bug in the panel. Week 3 had no snap data because the
    games had not kicked off, and the table showed 'projected 84.5, actual 0.0, error
    -84.5' for Amon-Ra St. Brown — a catastrophic-looking miss for a game that had not
    happened. It also inflated the summary's average error. An upcoming week has no
    outcome; it is not a zero."""
    from gridiron.report import player_panel as pp

    oos = pl.DataFrame({
        "season": [2026, 2026, 2026],
        "week": [1, 2, 3],
        "player_id": ["00-1"] * 3,
        "target": ["receiving_yards"] * 3,
        "active_pred": [68.7, 80.5, 84.5],
    })
    live = pl.DataFrame({"player_id": ["00-1"] * 3, "week": [1, 2, 3],
                         "target": ["receiving_yards"] * 3, "actual": [67.0, 142.0, 0.0]})
    rec = pp.track_record(oos, "00-1", 2026, played_weeks={1, 2}, live_actuals=live)
    assert rec["week"].to_list() == [1, 2]
    assert 3 not in rec["week"].to_list()


def test_shap_drivers_use_the_right_key_and_show_real_values():
    """Regression: render_drivers read `shap` while explain_row emits `shap_value`, so
    every driver displayed as '+0.0' — a panel of confident zeros."""
    from gridiron.report import player_panel as pp

    drivers = [
        {"feature": "pos_RB", "shap_value": 5.8075, "feature_value": 0.0},
        {"feature": "air_yards_share_L3", "shap_value": -5.7519, "feature_value": 0.0},
    ]
    out = pp.render_drivers(drivers)
    assert "+5.81" in out
    assert "-5.75" in out
    assert "+0.00" not in out


def test_shap_drivers_are_ranked_by_absolute_impact():
    from gridiron.report import player_panel as pp

    drivers = [
        {"feature": "small", "shap_value": 0.1},
        {"feature": "big_negative", "shap_value": -9.0},
    ]
    out = pp.render_drivers(drivers)
    assert out.index("big_negative") < out.index("small")


def test_track_record_prefers_live_actuals_over_the_frozen_snapshot():
    """The worst defect the audit found, and it was live on the board.

    `oos_predictions.parquet` freezes `actual` at train time via COALESCE(..., 0), so a
    game finishing afterwards is stored as 0.0 — indistinguishable from a genuine zero.
    Measured 2026-09-28: 531 of 981 week-3 rows (54.1%) carried a placeholder zero
    against a real outcome, and Justin Jefferson's panel showed 'projected 77.4, actual
    0.0, error -77.4' for a game in which he caught 2 for 32.

    The prediction is the frozen artifact; the outcome is a fact in the warehouse and
    must be read live. Nothing chains train to report, so the snapshot is stale by
    default rather than by accident."""
    from gridiron.report import player_panel as pp

    oos = pl.DataFrame({
        "season": [2026], "week": [3], "player_id": ["00-1"],
        "target": ["receiving_yards"], "cond_pred": [77.4],
        "actual": [0.0],                      # frozen placeholder from train time
    })
    live = pl.DataFrame({
        "player_id": ["00-1"], "week": [3],
        "target": ["receiving_yards"], "actual": [32.0],   # what really happened
    })
    rec = pp.track_record(oos, "00-1", 2026, played_weeks={3}, live_actuals=live)
    assert rec["actual"].to_list() == [32.0], "stale placeholder served instead of the real outcome"


def test_track_record_drops_rows_with_no_live_actual():
    """A row whose game has no box score yet must vanish, not fall back to the frozen
    zero — that fallback is exactly what produced the fabricated misses."""
    from gridiron.report import player_panel as pp

    oos = pl.DataFrame({
        "season": [2026], "week": [4], "player_id": ["00-1"],
        "target": ["receiving_yards"], "cond_pred": [70.0], "actual": [0.0],
    })
    live = pl.DataFrame({
        "player_id": ["00-1"], "week": [1],
        "target": ["receiving_yards"], "actual": [50.0],
    })
    assert pp.track_record(oos, "00-1", 2026, played_weeks={4}, live_actuals=live).height == 0


def test_track_record_never_falls_back_to_the_frozen_actual():
    """AUDIT.md E4: with an empty live-outcome frame the old code served the stored
    COALESCE-0 `actual` — the d22a0e8 fabricated-miss bug, re-opened. No live outcome
    means no record."""
    from gridiron.report import player_panel as pp

    oos = pl.DataFrame({"season": [2026], "week": [3], "player_id": ["00-1"],
                        "target": ["receiving_yards"], "active_pred": [77.4], "actual": [0.0]})
    assert pp.track_record(oos, "00-1", 2026, played_weeks={3}, live_actuals=pl.DataFrame()).height == 0
    assert pp.track_record(oos, "00-1", 2026, played_weeks={3}, live_actuals=None).height == 0


def test_summary_reports_misses_per_target_and_counts_weeks_not_rows():
    """AUDIT.md E2: the summary averaged |error| across receiving yards, rushing yards and
    receptions together and called 9 target-rows '9 weeks' (Jefferson: 'missed by 11.5'
    when his receiving miss was 29.6 over 3 weeks)."""
    from gridiron.report import player_panel as pp

    rec = pl.DataFrame({
        "target": ["receiving_yards"] * 3 + ["receptions"] * 3 + ["rushing_yards"] * 3,
        "week": [1, 2, 3] * 3,
        "pred": [80.0, 80.0, 80.0, 6.0, 6.0, 6.0, 1.0, 1.0, 1.0],
        "actual": [50.0, 110.0, 50.0, 3.0, 9.0, 3.0, 0.0, 2.0, 1.0],
    })
    out = pp.generate_summary({"display_name": "J"}, rec)
    assert "3 graded week(s)" in out
    assert "Rec yds 30.0" in out and "Rec 3.0" in out
    assert "11." not in out  # the blended number must not appear
