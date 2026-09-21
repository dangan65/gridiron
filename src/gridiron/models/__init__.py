"""Phase 4 — distributional models.

Two stages, composed, per PROJECT.md and ``contracts/features.md``:

    P(X > t)  =  P(active and used)  x  P(X > t | used)

Stage one (``P(active and used) = p_active x p_used_given_active``) is *consumed* from
Phase 2's ``signals`` table via the ``features`` table's Family 4 columns — this
package does not re-derive it. Stage two is fit here, per target, on the population
Phase 2 already defined as "used" (``targets + carries >= 3`` in that game, i.e.
``usage.USAGE_THRESHOLD``):

- ``rushing_yards`` / ``receiving_yards`` — a dense LightGBM quantile grid
  (``quantile.py``), which supports ``P(X > t)`` at any real ``t`` via monotone
  piecewise-linear interpolation between grid points plus a fitted exponential tail
  beyond the top quantile.
- ``receptions`` — negative binomial (``receptions.py``): a LightGBM Poisson-objective
  tree gives the conditional mean per player-week; dispersion ``alpha`` is fit once,
  pooled, via the Cameron-Trivedi auxiliary regression, and checked against the
  measured pooled var/mean ratio (1.245, 3+ targets, 2016-2025).

``dataset.py`` builds the modeling frame (features + labels + the "used" label);
``stage1.py`` composes ``P(active and used)``; ``distribution.py`` is the public
``P(X > t)`` interface and artifact loader; ``baseline.py`` is the trailing-3-week,
opponent-adjusted dumb baseline every target is benchmarked against; ``train.py``
orchestrates walk-forward evaluation plus the final production fit saved to
``models/``.
"""
