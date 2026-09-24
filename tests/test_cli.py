"""Smoke tests for the typer CLI — help text loads, unimplemented commands fail loud
with a nonzero exit rather than an ImportError or a silent no-op, and unknown sources
are rejected."""

from __future__ import annotations

from typer.testing import CliRunner

from gridiron.cli import app

runner = CliRunner()


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("ingest", "warehouse", "features", "train", "calibrate", "lines"):
        assert cmd in result.stdout


def test_unimplemented_phase_commands_fail_loud() -> None:
    # 'features' (Phase 3), 'signals' (Phase 2), 'train'/'project' (Phase 4), and
    # 'calibrate' (Phase 5) are implemented and excluded here — see tests/test_models.py
    # for their coverage. 'calibrate' is not smoke-tested via CliRunner.invoke() here
    # because a real invocation walks forward over the full warehouse history and fits
    # ~170 LightGBM boosters (same reason 'train' isn't invoked here either).
    # `report` implemented 2026-09-23 (the projections board); `ev` stays a stub
    # permanently — posted lines and EV were cancelled from scope on 2026-09-22.
    for cmd in ("backtest", "ev", "weekly"):
        result = runner.invoke(app, [cmd])
        assert result.exit_code == 1
        assert "not implemented yet" in result.output


def test_train_help_lists_expected_options() -> None:
    result = runner.invoke(app, ["train", "--help"])
    assert result.exit_code == 0
    assert "--seasons" in result.output


def test_project_help_lists_expected_options() -> None:
    result = runner.invoke(app, ["project", "--help"])
    assert result.exit_code == 0
    for opt in ("--season", "--week", "--player-id", "--target", "--threshold"):
        assert opt in result.output


def test_features_requires_season_or_seasons() -> None:
    result = runner.invoke(app, ["features"])
    assert result.exit_code != 0


def test_lines_parse_stub_fails_loud() -> None:
    result = runner.invoke(app, ["lines", "parse"])
    assert result.exit_code == 1
    assert "not implemented yet" in result.output


def test_ingest_rejects_unknown_source() -> None:
    result = runner.invoke(app, ["ingest", "--season", "2019", "--sources", "not_a_real_source"])
    assert result.exit_code != 0


def test_ingest_requires_season_or_seasons() -> None:
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code != 0


def test_report_command_is_implemented_and_takes_season_and_week() -> None:
    """`gridiron report` generates the projections board — the deliverable that replaced
    the cancelled EV board (scope change 2026-09-22)."""
    result = runner.invoke(app, ["report", "--help"])
    assert result.exit_code == 0
    assert "--season" in result.stdout
    assert "--week" in result.stdout
