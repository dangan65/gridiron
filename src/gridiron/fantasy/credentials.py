"""Loading the user's own account credentials, safely.

Permitted under D-0051: the earlier blanket "no API keys, no accounts" rule meant *no
paid vendors*, not *no user logins*. An ESPN session cookie is a login, not a data
purchase.

Three handling rules, none optional:

1. **Credentials live in ``.secrets/`` (gitignored) or the environment.** Never the repo,
   never a committed file, never a Parquet cache, never a log line, never a generated
   report. An ESPN session cookie grants access to the user's whole ESPN account, not
   just one league.
2. **Nothing here ever asks the user to paste a credential into conversation** — the
   transcript is retained. The user writes the file; ``.secrets/README.md`` explains how.
3. **A missing credential means "that platform is unavailable."** Never a crash, and
   never a silent empty that reads as "you have no players".
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from gridiron.paths import PROJECT_ROOT

SECRETS_DIR = PROJECT_ROOT / ".secrets"

#: Keys whose values must never be rendered, logged, or included in an error message.
_SENSITIVE = {"espn_s2", "swid", "access_token", "password", "token", "cookie"}


class CredentialsUnavailable(RuntimeError):
    """No usable credential for a platform. Carries no secret material."""


@dataclass
class Credentials:
    platform: str
    league_id: str
    season: int
    secrets: dict[str, str] = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:  # never leak secrets through a stack trace or a log
        return (
            f"Credentials(platform={self.platform!r}, league_id={self.league_id!r}, "
            f"season={self.season}, secrets=<{len(self.secrets)} redacted>)"
        )

    __str__ = __repr__

    def require(self, *keys: str) -> dict[str, str]:
        missing = [k for k in keys if not self.secrets.get(k)]
        if missing:
            raise CredentialsUnavailable(
                f"{self.platform}: missing {sorted(missing)} in .secrets/{self.platform}.json — "
                f"see .secrets/README.md. (Values are never printed.)"
            )
        return {k: self.secrets[k] for k in keys}


def _env_override(platform: str) -> dict[str, str]:
    """Environment wins over the file, so a user can keep nothing on disk at all."""
    prefix = f"GRIDIRON_{platform.upper()}_"
    return {
        k[len(prefix):].lower(): v
        for k, v in os.environ.items()
        if k.startswith(prefix) and v
    }


def load(platform: str) -> Credentials:
    """Credentials for ``platform``, or raise ``CredentialsUnavailable``.

    Raising is deliberate: the caller turns this into "platform unavailable, here is how
    to set it up" on the board. Returning an empty roster instead would render as "you
    have no players", which is the silent-empty failure this project keeps producing.
    """
    env = _env_override(platform)
    path = SECRETS_DIR / f"{platform}.json"
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise CredentialsUnavailable(
                f"{platform}: .secrets/{platform}.json is not valid JSON ({exc.msg} at "
                f"line {exc.lineno}). Fix the file; its contents are not shown here."
            ) from None
    merged = {**{k: str(v) for k, v in data.items()}, **env}
    if not merged:
        raise CredentialsUnavailable(
            f"{platform}: no credentials found. Write .secrets/{platform}.json or set "
            f"GRIDIRON_{platform.upper()}_* environment variables — see .secrets/README.md."
        )
    league_id = merged.pop("league_id", "")
    season = int(merged.pop("season", 0) or 0)
    if not league_id:
        raise CredentialsUnavailable(f"{platform}: league_id is required.")
    return Credentials(platform=platform, league_id=league_id, season=season, secrets=merged)


def redact(payload: object) -> object:
    """Recursively blank anything sensitive, for safe logging of a request or response."""
    if isinstance(payload, dict):
        return {
            k: ("<redacted>" if k.lower() in _SENSITIVE else redact(v))
            for k, v in payload.items()
        }
    if isinstance(payload, (list, tuple)):
        return [redact(v) for v in payload]
    return payload
