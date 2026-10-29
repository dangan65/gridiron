"""Smoke tests for the typer CLI — help text loads, cancelled commands are gone, unknown
sources are rejected, and the calibrate summary is wired correctly."""

from __future__ import annotations

from typer.testing import CliRunner

from gridiron.cli import app

runner = CliRunner()


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("ingest", "warehouse", "signals", "features", "train", "calibrate", "report", "weekly"):
        assert cmd in result.stdout


def test_cancelled_scope_commands_are_gone() -> None:
    """D-0048 cancelled posted lines and EV. Their stubs promised 'lands in Phase 6',
    a phase that will never come, and `ingest --sources lines` exited 0 after doing
    nothing (AUDIT.md C4)."""
    for argv in (["ev"], ["backtest"], ["lines", "parse"]):
        result = runner.invoke(app, argv)
        assert result.exit_code == 2, argv  # typer: no such command
    result = runner.invoke(app, ["ingest", "--season", "2019", "--sources", "lines"])
    assert result.exit_code != 0


def test_train_takes_no_season_argument() -> None:
    """`--seasons` used to be accepted and ignored (AUDIT.md B11)."""
    result = runner.invoke(app, ["train", "--help"])
    assert result.exit_code == 0
    assert "--seasons" not in result.output


def test_calibrate_summary_prints_two_sided_coverage_and_writes_json(tmp_path, monkeypatch) -> None:
    """AUDIT.md B5: the summary line read a key the result doesn't have and crashed after
    writing the report, and a naive fix would have quoted naive pooled coverage '(target
    80%)', the number D-0038 forbids. Stub the heavy gate and check the plumbing."""
    import json

    from gridiron import cli

    cov = {"coverage": 0.745, "ci_lo_95": 0.735, "ci_hi_95": 0.755, "n": 6000, "frac_p10_zero": 0.0}
    fake = {
        "seasons_scored": [2017, 2026], "n_rows_scored": 1000,
        "targets": {t: {"calibrated": {"interval_coverage_two_sided_subset": cov},
                        "raw": {"interval_coverage_pooled": {**cov, "coverage": 0.91}}}
                    for t in ("rushing_yards", "receiving_yards", "receptions")},
        "production_calibrator_agreement": {"agree": True, "max_abs_diff": 0.004, "same_methods": True},
    }

    class _Con:
        def close(self):
            pass

    monkeypatch.setattr(cli.warehouse_mod, "open_warehouse", lambda: _Con())
    monkeypatch.setattr(cli.calib_mod, "run_full_report", lambda con: fake)
    monkeypatch.setattr(cli.findings_mod, "build_narrative_sections", lambda r: ("v", "f", "o"))
    monkeypatch.setattr(cli.calib_report, "render_html", lambda *a, **k: None)
    out = tmp_path / "calibration.html"
    result = runner.invoke(app, ["calibrate", "--report", str(out)])
    assert result.exit_code == 0, result.output
    assert "two-sided coverage (calibrated) 74.5%" in result.output
    assert "91.0%" not in result.output  # the naive pooled figure is never quoted
    summary = json.loads((tmp_path / "calibration_summary.json").read_text())
    assert summary["coverage_two_sided_calibrated"]["receptions"]["coverage"] == 0.745


def test_project_help_lists_expected_options() -> None:
    result = runner.invoke(app, ["project", "--help"])
    assert result.exit_code == 0
    for opt in ("--season", "--week", "--player-id", "--target", "--threshold"):
        assert opt in result.output


def test_features_requires_season_or_seasons() -> None:
    result = runner.invoke(app, ["features"])
    assert result.exit_code != 0


def test_ingest_rejects_unknown_source() -> None:
    result = runner.invoke(app, ["ingest", "--season", "2019", "--sources", "not_a_real_source"])
    assert result.exit_code != 0


def test_ingest_requires_season_or_seasons() -> None:
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code != 0


def test_report_command_takes_optional_season_and_week() -> None:
    """`gridiron report` generates the projections board — the deliverable that replaced
    the cancelled EV board (scope change 2026-09-22)."""
    result = runner.invoke(app, ["report", "--help"])
    assert result.exit_code == 0
    assert "--season" in result.stdout
    assert "--week" in result.stdout
