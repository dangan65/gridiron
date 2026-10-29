# Credentials

Everything in this directory except this README is gitignored. Credential files are
never committed, cached, logged, or printed into a generated report. A missing
credential makes that source "unavailable", never a crash (PROJECT.md, D-0051).

Write the files yourself — do not paste credential values into a assistant conversation,
because the transcript is retained. Environment variables work too:
`GRIDIRON_<PLATFORM>_<KEY>` (e.g. `GRIDIRON_ESPN_ESPN_S2`), see
`src/gridiron/fantasy/credentials.py`.

## ESPN fantasy (private league)

Private ESPN leagues need two session cookies. They are **your login**, not a purchased
key — see D-0051. They grant access to your whole ESPN account, so treat them
accordingly. `espn_s2` rotates when you log out or change your password; a 401/403
means "refresh the cookies", not a bug.

To get them: log in to ESPN fantasy in a browser, open DevTools → Application →
Cookies → `espn.com`, and copy the values of `espn_s2` and `SWID`.

```bash
cat > .secrets/espn.json <<'JSON'
{"league_id": "123456", "season": 2026, "espn_s2": "<value>", "swid": "{<value>}"}
JSON
chmod 600 .secrets/espn.json
```

## CBS fantasy

Needs an `access_token` for your league. CBS's fantasy API is deprecated (its developer
centre is gone) and may stop working; every CBS failure says so. The token travels as a
query parameter, so HTTP request logging is kept at WARNING to keep it out of logs.

```bash
cat > .secrets/cbs.json <<'JSON'
{"league_id": "<league>", "season": 2026, "access_token": "<value>"}
JSON
chmod 600 .secrets/cbs.json
```

## Sleeper

Not implemented. D-0051 names it as permitted (its read API is public and needs no
credentials), but no adapter exists yet.
