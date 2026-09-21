"""The availability model — Phase 2.

Emits typed rows conforming to ``contracts/signals.md`` into the ``signals`` table:
``availability`` (P(active)), ``usage_given_active`` (P(used | active)),
``beneficiary`` (who absorbs a starter's work, per work type), and ``role_change``
(live-only, RSS-derived, ``backtestable = false``).

See ``gridiron.signals.build.build_signals`` for the orchestrator, and each submodule's
docstring for how its label/feature/confidence choices were made.
"""
