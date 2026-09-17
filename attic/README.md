# Attic — retired, not deleted

Moved here when the project narrowed to a CLI + static-report tool for player props
(rushing yards, receiving yards, receptions) ranked by EV.

Nothing here is wrong. It is simply out of scope for now, and it carried five of the
blockers found in the pre-build audit (the :443 bind permission, the `make stop`
orphan, the Caddy log path escaping the repo, the two missing Containerfiles, and the
macOS `::1` bind). Dropping this surface removed all five at once.

Restore any of it by moving the file back to its original path under the repo root.

| File | Was |
|---|---|
| `agents/frontend-dashboard.md` | React + Vite + Tailwind dashboard agent |
| `agents/infra-local-domain.md` | Caddy / local TLS / Makefile agent |
| `agents/api-backend.md` | FastAPI service agent |
| `skills/local-domain/` | Caddy + `.localhost` + internal TLS skill |
| `infra/Caddyfile` | Native reverse proxy (already fixed: :8443, dual-stack bind, in-repo log path) |
| `infra/Caddyfile.container` | Container variant (still had the `../` log-path bug) |
| `infra/compose.yml` | Optional compose path (referenced two Containerfiles that never existed) |
