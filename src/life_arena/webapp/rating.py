"""Bradley-Terry ratings for the fixed-set evaluation panel.

The public leaderboard deliberately refuses to compute Elo: its votes arrive
in whatever order users happen to create battles, and sequential Elo makes the
answer depend on that order. The panel is different -- the whole vote set is
available every time we rank, so we can fit the Bradley-Terry model to all of
it at once. The result is order-independent: re-running on the same votes in
any order gives the same table, which is what "adding one more model later
doesn't reshuffle history" requires.

Ties count as half a win for each side (the Davidson refinement needs a tie
parameter fitted from data we will not have enough of). ``both_bad`` votes
never reach this module: two entries failing a brief says nothing about their
relative strength.

Ratings are reported on the familiar Elo scale (anchored at 1500) because
that is the scale people already know how to read; the underlying fit is
still Bradley-Terry, not sequential Elo.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Hashable, Iterable

#: Virtual games against a reference opponent of fixed strength 1.0. This is a
#: proper prior, not a hack: without it an undefeated contestant has infinite
#: maximum-likelihood strength, and with very few votes the table would swing
#: wildly. One virtual win and one virtual loss pull everyone gently toward
#: the middle; real votes overwhelm them quickly.
PRIOR_GAMES = 2.0

ANCHOR = 1500
#: Elo's own scale constant: 400 rating points per factor-of-10 in strength.
SCALE = 400


#: Elo points per natural-log unit of strength: 400 / ln(10).
_ELO_PER_LOG = SCALE / math.log(10)


def _fit(
    outcomes: Iterable[tuple[Hashable, Hashable, float]],
    iterations: int,
    tolerance: float,
):
    """MM fit (Hunter 2004); returns (strengths, games-per-pair)."""
    wins: dict[Hashable, float] = defaultdict(float)
    games: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    players: set[Hashable] = set()
    for i, j, score_i in outcomes:
        if i == j:
            raise ValueError(f"a contestant cannot play itself: {i!r}")
        players.update((i, j))
        wins[i] += score_i
        wins[j] += 1.0 - score_i
        key = (i, j) if repr(i) <= repr(j) else (j, i)
        games[key] += 1.0

    if not players:
        return {}, games
    strength = {p: 1.0 for p in players}
    for _ in range(iterations):
        drift = 0.0
        updated = {}
        for p in players:
            numerator = wins[p] + PRIOR_GAMES / 2
            denominator = PRIOR_GAMES / (strength[p] + 1.0)
            for (i, j), n in games.items():
                if p == i or p == j:
                    other = j if p == i else i
                    denominator += n / (strength[p] + strength[other])
            updated[p] = numerator / denominator
        # Normalize the geometric mean to 1 so strengths cannot drift off to
        # infinity together; only ratios are identified by the model.
        log_mean = sum(math.log(v) for v in updated.values()) / len(updated)
        for p, value in updated.items():
            value /= math.exp(log_mean)
            drift = max(drift, abs(math.log(value) - math.log(strength[p])))
            strength[p] = value
        if drift < tolerance:
            break
    return strength, games


def bradley_terry(
    outcomes: Iterable[tuple[Hashable, Hashable, float]],
    *,
    iterations: int = 1000,
    tolerance: float = 1e-10,
) -> dict[Hashable, int]:
    """Fit strengths from ``(winner_share)`` outcomes and return Elo-scale ints.

    ``outcomes`` yields ``(i, j, score_i)`` where ``score_i`` is 1.0 for an
    ``i`` win, 0.0 for a loss and 0.5 for a tie. Contestants that appear only
    here and never in a decided or tied game still get a (prior-only) rating.
    """
    strength, _ = _fit(list(outcomes), iterations, tolerance)
    return {
        p: round(ANCHOR + SCALE * math.log10(s)) for p, s in strength.items()
    }


def bradley_terry_ci(
    outcomes: Iterable[tuple[Hashable, Hashable, float]],
    *,
    iterations: int = 1000,
    tolerance: float = 1e-10,
) -> dict[Hashable, tuple[int, int]]:
    """Ratings with a 95% half-width, from the fit's own Fisher information.

    Each game between ``i`` and ``j`` carries information ``p(1-p)`` about
    ``i``'s log-strength, where ``p`` is the fitted win probability -- so a
    rating's certainty comes straight out of the model rather than a separate
    bootstrap. Opponent uncertainty is ignored (their ratings are treated as
    known), which understates the interval slightly when the whole roster is
    new; on a panel where incumbents hold most of the votes the newcomer's
    own games dominate, and this is the honest cheap estimate.

    The half-width is what the leaderboard prints after ``±``: about
    ``680/sqrt(n)`` Elo at even strength, which is the same arithmetic as
    "100 votes resolve a 100-point gap".
    """
    strength, games = _fit(list(outcomes), iterations, tolerance)
    out: dict[Hashable, tuple[int, int]] = {}
    for p, s in strength.items():
        p_virtual = s / (s + 1.0)
        information = PRIOR_GAMES * p_virtual * (1.0 - p_virtual)
        for (i, j), n in games.items():
            if p == i or p == j:
                other = j if p == i else i
                p_win = s / (s + strength[other])
                information += n * p_win * (1.0 - p_win)
        half_width = 1.96 * _ELO_PER_LOG / math.sqrt(information)
        out[p] = (round(ANCHOR + SCALE * math.log10(s)), round(half_width))
    return out
