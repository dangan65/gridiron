"""Fantasy adapters — read-only, credential-safe, loud on failure.

No credentials are needed to run these. Everything that touches a real account is
exercised through a stubbed transport, because a test suite that only passes when the
user happens to be logged in is a test suite that stops running.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from gridiron.fantasy import board, cbs, espn
from gridiron.fantasy import credentials as cred
from gridiron.fantasy.roster import map_players, normalize_name, normalize_team

ROSTER_REF = pl.DataFrame({
    "gsis_id": ["00-1", "00-2", "00-3", "00-4"],
    "display_name": ["Amon-Ra St. Brown", "Rachaad White", "Jacory Croskey-Merritt", "Josh Allen"],
    "team": ["DET", "WAS", "WAS", "BUF"],
})


# --- credential handling -------------------------------------------------------------


def test_missing_credentials_raise_rather_than_return_empty():
    """An empty roster would render as 'you have no players'. The silent-empty failure
    this project keeps producing (load_oos's 453 blank tables, D-0027) must not recur in
    the one place a reader is looking at their own team."""
    with pytest.raises(cred.CredentialsUnavailable) as exc:
        cred.load("definitely_not_a_platform")
    assert "no credentials found" in str(exc.value)


def test_credentials_never_render_secret_values(tmp_path, monkeypatch):
    """repr/str must not leak. A stack trace or a log line is the most likely accidental
    disclosure path for a cookie that authorises the user's whole ESPN account."""
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    (tmp_path / "espn.json").write_text(json.dumps({
        "league_id": "123", "season": 2026, "espn_s2": "SUPERSECRET", "swid": "{SWIDVAL}"
    }))
    c = cred.load("espn")
    for rendered in (repr(c), str(c), f"{c}"):
        assert "SUPERSECRET" not in rendered
        assert "SWIDVAL" not in rendered
        assert "redacted" in rendered
    # but the values are still usable by the adapter
    assert c.require("espn_s2")["espn_s2"] == "SUPERSECRET"


def test_require_names_missing_keys_without_printing_any_value(tmp_path, monkeypatch):
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    (tmp_path / "espn.json").write_text(json.dumps({"league_id": "1", "espn_s2": "x"}))
    with pytest.raises(cred.CredentialsUnavailable) as exc:
        cred.load("espn").require("espn_s2", "swid")
    assert "swid" in str(exc.value)
    assert "x" not in str(exc.value).replace("espn.json", "")


def test_redact_blanks_sensitive_keys_recursively():
    payload = {"league_id": "1", "espn_s2": "abc", "nested": {"access_token": "t", "ok": 5}}
    out = cred.redact(payload)
    assert out["espn_s2"] == "<redacted>"
    assert out["nested"]["access_token"] == "<redacted>"
    assert out["nested"]["ok"] == 5
    assert out["league_id"] == "1"


def test_environment_overrides_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    (tmp_path / "cbs.json").write_text(json.dumps({"league_id": "fromfile", "access_token": "old"}))
    monkeypatch.setenv("GRIDIRON_CBS_ACCESS_TOKEN", "new")
    assert cred.load("cbs").require("access_token")["access_token"] == "new"


def test_malformed_json_is_reported_without_echoing_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    (tmp_path / "espn.json").write_text('{"espn_s2": "LEAKME"')  # truncated
    with pytest.raises(cred.CredentialsUnavailable) as exc:
        cred.load("espn")
    assert "not valid JSON" in str(exc.value)
    assert "LEAKME" not in str(exc.value)


# --- name mapping --------------------------------------------------------------------


def test_name_normalisation_handles_punctuation_and_suffixes():
    assert normalize_name("Amon-Ra St. Brown Jr.") == "amon ra st brown"
    assert normalize_name("Jacory Croskey-Merritt") == "jacory croskey merritt"


def test_team_abbreviations_are_reconciled():
    """Platforms disagree with nflverse: WSH/WAS, JAC/JAX, LAR/LA."""
    assert normalize_team("WSH") == "WAS"
    assert normalize_team("JAC") == "JAX"
    assert normalize_team("LAR") == "LA"


def test_mapping_resolves_on_name_and_team():
    r = map_players("espn", "My Team", [
        {"name": "Rachaad White", "team": "WSH", "position": "RB", "slot": "RB"},
    ], ROSTER_REF)
    assert r.gsis_ids == ["00-2"]
    assert r.matched[0]["match_method"] == "name_team"


def test_mapping_falls_back_to_a_unique_name_when_teams_disagree():
    """A player traded mid-week carries a stale team on one side. A unique full-name
    match is safer than dropping a starter."""
    r = map_players("espn", "My Team", [
        {"name": "Rachaad White", "team": "TB", "position": "RB", "slot": "RB"},
    ], ROSTER_REF)
    assert r.gsis_ids == ["00-2"]
    assert r.matched[0]["match_method"] == "name_only"


def test_unmatched_players_are_reported_not_dropped():
    """contracts/lines.md precedent. A quietly missing starter reads as 'the model has no
    opinion on him', which is worse than saying it could not resolve the name."""
    r = map_players("espn", "My Team", [
        {"name": "Amon-Ra St. Brown", "team": "DET", "position": "WR", "slot": "WR"},
        {"name": "Some Undrafted Rookie", "team": "NYJ", "position": "WR", "slot": "BE"},
    ], ROSTER_REF)
    assert len(r.matched) == 1
    assert len(r.unmatched) == 1
    assert r.unmatched[0]["name"] == "Some Undrafted Rookie"
    assert r.match_rate == 0.5


# --- adapters: failure modes, via stubbed transport ----------------------------------


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text or json.dumps(payload or {})

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def _creds(platform="espn"):
    return cred.Credentials(platform=platform, league_id="123", season=2026,
                            secrets={"espn_s2": "a", "swid": "b", "access_token": "t"})


@pytest.mark.parametrize("status", [401, 403])
def test_espn_expired_cookies_say_so_plainly(monkeypatch, status):
    """espn_s2 rotates on logout and password change, so this is the EXPECTED failure.
    It must read as 'refresh your cookies', not as a bug."""
    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp(status))
    with pytest.raises(espn.ESPNUnavailable) as exc:
        espn.fetch_rosters(_creds())
    assert "rotates" in str(exc.value)
    assert "not a bug" in str(exc.value)


def test_espn_authenticated_but_empty_raises_rather_than_returning_nothing(monkeypatch):
    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp(200, {"teams": []}))
    with pytest.raises(espn.ESPNUnavailable) as exc:
        espn.fetch_rosters(_creds())
    assert "no teams" in str(exc.value)


def test_espn_parses_a_roster_and_resolves_slots(monkeypatch):
    payload = {
        "settings": {"proTeams": [{"id": 8, "abbrev": "DET"}]},
        "teams": [{
            "id": 1, "name": "My Squad",
            "roster": {"entries": [
                {"lineupSlotId": 4, "playerPoolEntry": {"player": {
                    "fullName": "Amon-Ra St. Brown", "proTeamId": 8,
                    "defaultPositionId": 3, "injuryStatus": "ACTIVE"}}},
                {"lineupSlotId": 20, "playerPoolEntry": {"player": {
                    "fullName": "Bench Guy", "proTeamId": 8,
                    "defaultPositionId": 2, "injuryStatus": "ACTIVE"}}},
            ]},
        }],
    }
    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp(200, payload))
    teams = espn.fetch_rosters(_creds())
    assert teams[0]["team_name"] == "My Squad"
    slots = {p["name"]: p["slot"] for p in teams[0]["players"]}
    assert slots["Amon-Ra St. Brown"] == "WR"
    assert slots["Bench Guy"] == "BE"
    assert teams[0]["players"][0]["team"] == "DET"


def test_espn_ambiguous_team_lists_the_options_rather_than_guessing(monkeypatch):
    """Guessing would silently analyse somebody else's squad."""
    payload = {"settings": {"proTeams": []}, "teams": [
        {"id": 1, "name": "Alpha", "roster": {"entries": []}},
        {"id": 2, "name": "Beta", "roster": {"entries": []}},
    ]}
    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp(200, payload))
    with pytest.raises(espn.ESPNUnavailable) as exc:
        espn.fetch_my_roster(_creds())
    assert "Alpha" in str(exc.value) and "Beta" in str(exc.value)


def test_cbs_failures_always_name_deprecation(monkeypatch):
    """CBS retired its developer centre. A deprecated dependency that fails quietly gets
    mistaken for a finding about the user's roster, so every failure says why."""
    for status in (401, 404, 500):
        monkeypatch.setattr(cbs.httpx, "get", lambda *a, s=status, **k: _Resp(s))
        with pytest.raises(cbs.CBSUnavailable) as exc:
            cbs.fetch_rosters(_creds("cbs"))
        assert "deprecated" in str(exc.value).lower(), f"status {status} omitted deprecation"


def test_board_returns_a_reason_instead_of_raising(monkeypatch, tmp_path):
    """The board prints WHY a section is empty. An unexplained empty roster is the
    silent-empty failure mode again."""
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    mapped, reason = board.load_roster("espn", con=None, season=2026)
    assert mapped is None
    assert "no credentials found" in reason


def test_board_rejects_a_season_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(cred, "SECRETS_DIR", tmp_path)
    (tmp_path / "espn.json").write_text(json.dumps({
        "league_id": "1", "season": 2025, "espn_s2": "a", "swid": "b"}))
    mapped, reason = board.load_roster("espn", con=None, season=2026)
    assert mapped is None
    assert "2025" in reason and "2026" in reason


# --- cross-source join key ------------------------------------------------------------


def test_match_key_survives_punctuation_disagreement_between_sources():
    """Regression with a real cost. The expert-rankings feed strips punctuation in its
    own source data -- 'JaMarr Chase', 'DAndre Swift', 'TJ Hockenson', 'Amon-Ra St
    Brown'. normalize_name replaces punctuation with a SPACE, so "Ja'Marr Chase" became
    "ja marr chase" and never matched "jamarr chase".

    The miss was not cosmetic: unmatched players carried a null roster percentage, which
    Waiver Central read as "available", and Ja'Marr Chase was offered as a waiver
    pickup."""
    from gridiron.fantasy.roster import match_key

    pairs = [
        ("Ja'Marr Chase", "JaMarr Chase"),
        ("D'Andre Swift", "DAndre Swift"),
        ("T.J. Hockenson", "TJ Hockenson"),
        ("Amon-Ra St. Brown", "Amon-Ra St Brown"),
        ("Jaxon Smith-Njigba", "Jaxon Smith Njigba"),
    ]
    for ours, theirs in pairs:
        assert match_key(ours) == match_key(theirs), f"{ours!r} != {theirs!r}"


def test_match_key_still_separates_genuinely_different_players():
    from gridiron.fantasy.roster import match_key

    assert match_key("Chase Brown") != match_key("Ja'Marr Chase")
    assert match_key("Michael Wilson") != match_key("Michael Williams")
