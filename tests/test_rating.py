"""The panel's rating is a fit over all votes, not a fold over their order."""

from __future__ import annotations

import random

import pytest

from life_arena.webapp.rating import ANCHOR, bradley_terry


def games(pairs):
    return [(w, l, 1.0) for w, l in pairs]


def test_empty_input_ranks_nobody():
    assert bradley_terry([]) == {}


def test_a_dominant_record_orders_the_table():
    votes = games([("a", "b")] * 10 + [("b", "c")] * 10)
    table = bradley_terry(votes)
    assert table["a"] > table["b"] > table["c"]


def test_vote_order_does_not_change_the_answer():
    """The reason this exists instead of sequential Elo."""
    votes = games(
        [("a", "b")] * 7 + [("b", "a")] * 3 + [("b", "c")] * 6 + [("c", "a")] * 2
    ) + [("a", "c", 0.5)] * 4
    shuffled = list(votes)
    random.Random(7).shuffle(shuffled)
    assert bradley_terry(votes) == bradley_terry(shuffled)


def test_an_even_record_is_an_even_rating():
    table = bradley_terry(games([("a", "b")] * 5 + [("b", "a")] * 5))
    assert table["a"] == table["b"] == ANCHOR


def test_ties_pull_ratings_together():
    decided = bradley_terry(games([("a", "b")] * 6))
    with_ties = bradley_terry(games([("a", "b")] * 6) + [("a", "b", 0.5)] * 12)
    assert with_ties["a"] - with_ties["b"] < decided["a"] - decided["b"]


def test_an_undefeated_contestant_stays_finite():
    """The prior is what keeps a 3-0 newcomer from an infinite rating."""
    table = bradley_terry(games([("new", "old")] * 3))
    assert table["new"] > table["old"]
    assert table["new"] - table["old"] < 800, "three votes must not read as certainty"


def test_adding_a_contestant_leaves_old_relative_order_alone():
    """Growing the roster must not reshuffle what earlier votes established."""
    old = bradley_terry(games([("a", "b")] * 8 + [("b", "a")] * 2))
    grown = bradley_terry(
        games([("a", "b")] * 8 + [("b", "a")] * 2 + [("c", "b")] * 5)
    )
    assert old["a"] > old["b"]
    assert grown["a"] > grown["b"], "c's arrival must not flip a over b"


def test_self_play_is_rejected():
    with pytest.raises(ValueError):
        bradley_terry([("a", "a", 1.0)])


def test_the_interval_shrinks_with_the_square_root_of_votes():
    """More votes, tighter interval -- at the advertised rate."""
    from life_arena.webapp.rating import bradley_terry_ci

    def half_width(n):
        votes = games([("a", "b")] * (n // 2) + [("b", "a")] * (n // 2))
        return bradley_terry_ci(votes)["a"][1]

    # ~680/sqrt(n) at even strength; the prior tightens small n slightly.
    assert 55 <= half_width(100) <= 70
    assert 17 <= half_width(1000) <= 23
    assert half_width(100) > half_width(400) > half_width(1600)


def test_ci_ratings_match_the_plain_fit():
    votes = games([("a", "b")] * 7 + [("b", "c")] * 5) + [("a", "c", 0.5)] * 3
    from life_arena.webapp.rating import bradley_terry, bradley_terry_ci
    plain = bradley_terry(votes)
    with_ci = bradley_terry_ci(votes)
    assert {p: r for p, (r, _) in with_ci.items()} == plain


def test_a_nearly_settled_matchup_still_reports_wide_uncertainty():
    """Three straight wins is a hint, not a verdict, and the interval says so."""
    from life_arena.webapp.rating import bradley_terry_ci
    (rating, half), (_, _) = (
        bradley_terry_ci(games([("new", "old")] * 3))[p] for p in ("new", "old")
    )
    assert half > 200, "±200 分以上——三票就是三票"
