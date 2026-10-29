"""`gridiron espn-login` — sign in to ESPN in a browser window; the cookies save themselves.

ESPN has no third-party sign-in. Apps that "connect" an ESPN league do what this does:
open ESPN's own login page, let the user sign in there, and keep the two session
cookies (``espn_s2``, ``SWID``) the login sets.

- The window is a **fresh, private browser context** — it does not read the user's
  everyday Chrome profile, saved passwords, or any other site's cookies.
- The user types their password into ESPN's page. This code never sees it.
- Only ``espn_s2`` and ``SWID`` are kept, written straight to ``.secrets/espn.json``
  (gitignored, mode 600). Their values are never printed or logged (D-0051).
- It waits for ``espn_s2``, which exists only after a real login (``SWID`` is set for
  anonymous visitors too).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from gridiron.fantasy.credentials import SECRETS_DIR

ESPN_PATH = SECRETS_DIR / "espn.json"
LOGIN_URL = "https://www.espn.com/fantasy/football/"


class LoginFailed(RuntimeError):
    """The sign-in did not complete. Message is safe to display."""


def save_cookies(cookies: list[dict], path: Path = ESPN_PATH) -> dict:
    """Merge ``espn_s2``/``SWID`` from a browser cookie list into the credentials file,
    keeping league_id/team_id/season. Returns the non-secret fields, for display."""
    jar = {c["name"]: c["value"] for c in cookies if "espn.com" in c.get("domain", "")}
    if "espn_s2" not in jar or "SWID" not in jar:
        raise LoginFailed("ESPN did not set a login cookie — the sign-in did not finish.")
    data = json.loads(path.read_text()) if path.exists() else {}
    data["espn_s2"], data["swid"] = jar["espn_s2"], jar["SWID"]
    data.setdefault("season", 2026)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return {k: data.get(k) for k in ("league_id", "team_id", "season")}


def login(timeout_s: int = 300) -> dict:
    """Open the window, wait up to ``timeout_s`` for the user to sign in, save."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=False)  # installed Chrome
        except Exception:  # noqa: BLE001 — no Chrome: fall back to Playwright's own browser
            try:
                browser = p.chromium.launch(headless=False)
            except Exception as exc:  # noqa: BLE001
                raise LoginFailed(
                    "No browser available. Install Google Chrome, or run "
                    "`uv run playwright install chromium` (~150 MB)."
                ) from exc
        context = browser.new_context()
        page = context.new_page()
        page.goto(LOGIN_URL)
        deadline = time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
                cookies = context.cookies()
                if any(c["name"] == "espn_s2" for c in cookies):
                    time.sleep(2)  # let ESPN finish setting the pair
                    return save_cookies(context.cookies())
                if not browser.is_connected() or not context.pages:
                    raise LoginFailed("The window was closed before sign-in finished.")
                time.sleep(1)
        finally:
            try:
                browser.close()
            except Exception:  # noqa: BLE001 — already closed by the user
                pass
    raise LoginFailed(f"No sign-in within {timeout_s // 60} minutes.")
