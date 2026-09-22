"""Phase 5 — the calibration gate.

Nothing in Phase 6+ is permitted to run on top of an uncalibrated model. This package
is adversarial by construction: it does not reuse Phase 4's own walk-forward evaluation
(``models/train.py::run_walk_forward``) as its evidence, because that evaluation was
produced by the same pass that built the model and is explicitly documented there as a
sanity check, not a gate. ``calibration.py`` re-derives the walk-forward fit
independently and adds the one thing nothing upstream has tested: the **composed**
probability ``P(active) x P(used | active) x P(X > t | used)`` against realized
outcomes, unconditionally, across a dense threshold grid, split by position.
"""
