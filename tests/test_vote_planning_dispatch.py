from copy import deepcopy

import pytest

from life_arena.vote_planning.dispatch import next_assignment


def assignment(sequence_no, **changes):
    row = {
        "assignment_id": f"assignment-{sequence_no}",
        "reviewer_id": "reviewer-one",
        "sequence_no": sequence_no,
        "round_id": "round-one",
        "plan_id": "plan-one",
        "pair_id": f"pair-{sequence_no}",
        "task_id": f"task-{sequence_no}",
        "domain": "video_edit",
        "artifact_a": "artifact-a",
        "artifact_b": "artifact-b",
        "kind": "first",
        "repeat_source_assignment_id": None,
        "repeat_of": None,
        "repeat_stratum": None,
        "shown_left": "artifact-a",
        "min_repeat_gap_seconds": 900,
        "min_intervening_firsts": 15,
    }
    row.update(changes)
    return row


def repeat(source, sequence_no, **changes):
    row = {
        **source,
        "assignment_id": f"assignment-{sequence_no}",
        "sequence_no": sequence_no,
        "kind": "repeat",
        "repeat_source_assignment_id": source["assignment_id"],
        "repeat_stratum": "overlap",
        "shown_left": "artifact-b",
    }
    row.update(changes)
    return row


def completion(row, completed_at=1000, choice="a", **changes):
    result = {
        "assignment_id": row["assignment_id"],
        "choice": choice,
        "completed_at": completed_at,
        "vote_id": f"vote-{row['assignment_id']}",
    }
    result.update(changes)
    return result


def repeat_case(first_count=15):
    source = assignment(1)
    second = repeat(source, 2)
    firsts = [assignment(index + 3) for index in range(first_count)]
    later = assignment(100)
    rows = [source, second, *firsts, later]
    done = [completion(source)] + [
        completion(row, 1001 + index) for index, row in enumerate(firsts)
    ]
    return rows, done


def test_empty_list_has_no_work():
    assert next_assignment([], [], now=0) is None


def test_sequence_order_not_input_order_selects_first_unfinished_row():
    first, second, third = [assignment(index) for index in (1, 2, 3)]
    assert next_assignment([third, second, first], [completion(first)], now=2000) == second


@pytest.mark.parametrize("stratum", ["overlap", "nonoverlap"])
def test_repeat_only_needs_its_own_reviewer_not_other_reviewers_firsts(stratum):
    rows, done = repeat_case()
    rows[1]["repeat_stratum"] = stratum
    assert next_assignment(rows, done, now=1900) == rows[1]


@pytest.mark.parametrize(
    "first_count,now,expected_kind",
    [(15, 1899.999, "first"), (14, 1900, "first"), (15, 1900, "repeat")],
)
def test_900_seconds_and_15_firsts_are_independent_inclusive_gates(
    first_count, now, expected_kind
):
    rows, done = repeat_case(first_count)
    selected = next_assignment(rows, done, now=now)
    assert selected["kind"] == expected_kind
    assert selected == (rows[1] if expected_kind == "repeat" else rows[-1])


@pytest.mark.parametrize("choice", ["a", "b", "tie", "both_bad"])
def test_all_non_skip_choices_are_successful_for_source_and_intervening_firsts(choice):
    rows, done = repeat_case()
    for record in done:
        record["choice"] = choice
    assert next_assignment(rows, done, now=1900) == rows[1]


@pytest.mark.parametrize("choice", ["skip", "skipped"])
def test_skipped_source_blocks_only_its_repeat_and_is_never_reassigned(choice):
    rows, done = repeat_case()
    done[0]["choice"] = choice
    assert next_assignment(rows, done, now=1900) == rows[-1]
    assert next_assignment(rows[:-1], done, now=1900) is None


def test_unfinished_source_blocks_repeat_but_not_a_later_first():
    source = assignment(2)
    second = repeat(source, 1, min_repeat_gap_seconds=0, min_intervening_firsts=0)
    assert next_assignment([second, source], [], now=2000) == source


@pytest.mark.parametrize("choice", ["a", "skip", "skipped"])
def test_gap_is_since_latest_same_pair_submission_including_repeats_and_skips(choice):
    source = assignment(1)
    previous = repeat(source, 2, min_intervening_firsts=0)
    second = repeat(source, 3, min_intervening_firsts=0)
    rows = [source, previous, second]
    # Deliberately not ordered by submission time.
    done = [completion(previous, 1800, choice), completion(source)]
    assert next_assignment(rows, done, now=2699) is None
    assert next_assignment(rows, done, now=2700) == second


@pytest.mark.parametrize("choice", ["skip", "skipped"])
def test_skipped_firsts_do_not_fill_intervening_first_gate(choice):
    rows, done = repeat_case()
    done[-1]["choice"] = choice
    assert next_assignment(rows, done, now=1900) == rows[-1]


def test_completed_repeats_do_not_fill_intervening_first_gate():
    rows, done = repeat_case(14)
    old_first = assignment(90)
    old_repeat = repeat(old_first, 91)
    rows.extend([old_first, old_repeat])
    done.extend([completion(old_first, 999), completion(old_repeat, 1100)])
    assert next_assignment(rows, done, now=1900) == rows[16]


@pytest.mark.parametrize("pair_source_index", [0, 2])
def test_intervening_firsts_count_distinct_pairs_excluding_source_pair(pair_source_index):
    rows, done = repeat_case()
    rows[-2]["pair_id"] = rows[pair_source_index]["pair_id"]
    assert next_assignment(rows, done, now=1900) == rows[-1]


@pytest.mark.parametrize("timestamp", [999, 1000])
def test_firsts_completed_before_or_at_source_time_do_not_fill_gate(timestamp):
    rows, done = repeat_case()
    done[-1]["completed_at"] = timestamp
    assert next_assignment(rows, done, now=1900) == rows[-1]


def test_successful_firsts_across_domains_fill_the_same_gate():
    rows, done = repeat_case()
    for row in rows[2:17:2]:
        row["domain"] = "interior_design"
    assert next_assignment(rows, done, now=1900) == rows[1]


def test_repeat_gates_use_record_values_instead_of_hardcoded_defaults():
    source = assignment(1)
    second = repeat(source, 2, min_repeat_gap_seconds=0, min_intervening_firsts=0)
    assert next_assignment([source, second], [completion(source)], now=1000) == second


def test_active_refresh_keeps_id_and_sides_without_expiry_or_sequence_preemption():
    earlier = assignment(1)
    active = assignment(2, shown_left="artifact-b", lease_expires_at=1)
    for now in (1000, 1_000_000_000):
        selected = next_assignment(
            [earlier, active], [], now=now, active_assignment_id=active["assignment_id"]
        )
        assert selected == active
        assert selected is not active


def test_active_repeat_is_resumed_without_rechecking_repeat_gates():
    rows, done = repeat_case(0)
    assert next_assignment(rows, done, now=1000) == rows[-1]
    assert next_assignment(
        rows, done, now=1000, active_assignment_id=rows[1]["assignment_id"]
    ) == rows[1]


@pytest.mark.parametrize("choice", ["a", "b", "tie", "both_bad", "skip", "skipped"])
def test_completed_rows_are_terminal_even_if_marked_active(choice):
    first, second = assignment(1), assignment(2)
    done = [completion(first, choice=choice)]
    assert next_assignment(
        [first, second], done, now=2000, active_assignment_id=first["assignment_id"]
    ) == second
    assert next_assignment([first], done, now=2000) is None


def test_two_reviewers_are_rejected_even_if_all_work_is_completed():
    first = assignment(1)
    second = assignment(2, reviewer_id="reviewer-two")
    with pytest.raises(ValueError, match="one reviewer"):
        next_assignment([first, second], [completion(first), completion(second)], now=2000)


def test_more_than_150_same_day_completions_do_not_cap_dispatch():
    rows = [assignment(index) for index in range(1, 153)]
    done = [completion(row, index) for index, row in enumerate(rows[:-1])]
    assert len(done) == 151
    assert next_assignment(rows, done, now=1000) == rows[-1]


def test_all_metadata_is_deep_copied_without_blinding_or_input_mutation():
    row = assignment(
        1,
        account_id="account-one",
        metadata={"reviewers": ["reviewer-one"], "paths": ["artifact.mp4"]},
        repeat_of="preserve-this-value",
    )
    rows, done = [row], []
    original = deepcopy((rows, done))
    selected = next_assignment(rows, done, now=1000)
    assert selected == row
    assert (rows, done) == original
    selected["metadata"]["paths"].append("new.mp4")
    selected["metadata"]["reviewers"].clear()
    assert (rows, done) == original
    assert next_assignment(rows, done, now=1000) == row


def test_iterables_and_unsorted_completion_history_are_supported_without_mutation():
    rows, done = repeat_case()
    rows.reverse()
    done.reverse()
    original = deepcopy((rows, done))
    assert next_assignment(iter(rows), iter(done), now=1900) == rows[-2]
    assert (rows, done) == original


def test_identical_completion_retries_are_deduplicated_not_counted_as_extra_firsts():
    rows, done = repeat_case(1)
    retried = done + [deepcopy(done[-1]) for _ in range(20)]
    assert next_assignment(rows, retried, now=1900) == rows[-1]
    rows[1]["min_intervening_firsts"] = 1
    assert next_assignment(rows, retried, now=1900) == rows[1]


@pytest.mark.parametrize(
    "changes", [{"choice": "b"}, {"completed_at": 1001}, {"vote_id": "other"}, {"extra": True}]
)
def test_conflicting_duplicate_completions_are_rejected(changes):
    row = assignment(1)
    first = completion(row)
    with pytest.raises(ValueError, match="conflicting completions"):
        next_assignment([row], [first, {**first, **changes}], now=2000)


def test_completion_outside_full_assignment_list_is_rejected():
    with pytest.raises(ValueError, match="completion assignment_id"):
        next_assignment([assignment(1)], [completion(assignment(2))], now=2000)


@pytest.mark.parametrize("source_id", [None, "missing", "assignment-2"])
def test_missing_or_self_referencing_source_is_rejected(source_id):
    source = assignment(1)
    second = repeat(source, 2, repeat_source_assignment_id=source_id)
    with pytest.raises(ValueError, match="repeat source"):
        next_assignment([source, second], [], now=2000)


def test_source_must_be_the_same_pair():
    source = assignment(1)
    second = repeat(source, 2, pair_id="another-pair")
    with pytest.raises(ValueError, match="same-pair first"):
        next_assignment([source, second], [], now=2000)


def test_repeat_to_repeat_source_chain_is_rejected():
    source = assignment(1)
    second = repeat(source, 2)
    third = repeat(second, 3)
    with pytest.raises(ValueError, match="same-pair first"):
        next_assignment([source, second, third], [], now=2000)


def test_first_with_a_source_is_rejected():
    source = assignment(1, repeat_source_assignment_id="assignment-2")
    with pytest.raises(ValueError, match="first must not have a repeat source"):
        next_assignment([source, assignment(2)], [], now=2000)


@pytest.mark.parametrize("now", [float("nan"), float("inf"), -float("inf"), "1000", True])
def test_nonfinite_or_nonnumeric_now_is_rejected(now):
    with pytest.raises(ValueError, match="now must be a finite number"):
        next_assignment([], [], now=now)


@pytest.mark.parametrize(
    "changes",
    [
        {"sequence_no": -1},
        {"sequence_no": 1.5},
        {"sequence_no": True},
        {"kind": "unknown"},
        {"shown_left": "left"},
        {"repeat_stratum": "overlap"},
    ],
)
def test_common_invalid_assignment_values_are_rejected(changes):
    with pytest.raises(ValueError):
        next_assignment([{**assignment(1), **changes}], [], now=2000)


@pytest.mark.parametrize(
    "changes",
    [
        {"min_repeat_gap_seconds": -1},
        {"min_repeat_gap_seconds": float("nan")},
        {"min_repeat_gap_seconds": float("inf")},
        {"min_intervening_firsts": -1},
        {"min_intervening_firsts": 1.5},
        {"min_intervening_firsts": True},
        {"repeat_stratum": None},
        {"repeat_stratum": "unknown"},
    ],
)
def test_invalid_repeat_gates_and_strata_are_rejected(changes):
    source = assignment(1)
    with pytest.raises(ValueError):
        next_assignment([source, repeat(source, 2, **changes)], [], now=2000)


@pytest.mark.parametrize(
    "changes", [{"choice": "unknown"}, {"completed_at": float("nan")}, {"completed_at": True}]
)
def test_common_invalid_completion_values_are_rejected(changes):
    row = assignment(1)
    with pytest.raises(ValueError):
        next_assignment([row], [completion(row, **changes)], now=2000)


@pytest.mark.parametrize("field", ["assignment_id", "sequence_no"])
def test_duplicate_assignment_ids_or_sequences_are_rejected(field):
    first, second = assignment(1), assignment(2)
    second[field] = first[field]
    with pytest.raises(ValueError):
        next_assignment([first, second], [], now=2000)


def test_unknown_active_id_is_rejected():
    with pytest.raises(ValueError, match="active_assignment_id"):
        next_assignment([assignment(1)], [], now=2000, active_assignment_id="missing")


@pytest.mark.parametrize("active", [False, True])
def test_unavailable_pairs_are_skipped_even_when_active(active):
    first, second = assignment(1), assignment(2)
    assert next_assignment(
        [first, second],
        [],
        now=2000,
        active_assignment_id=first["assignment_id"] if active else None,
        unavailable_pair_ids=(pair for pair in [first["pair_id"]]),
    ) == second
    assert next_assignment(
        [first], [], now=2000, unavailable_pair_ids=[first["pair_id"]]
    ) is None


def test_unavailable_source_pair_is_retained_for_validation_but_not_dispatched():
    rows, done = repeat_case()
    assert next_assignment(
        rows, done, now=1900, unavailable_pair_ids=[rows[0]["pair_id"]]
    ) == rows[-1]


def test_successful_firsts_of_now_unavailable_pairs_still_count_as_history():
    rows, done = repeat_case()
    assert next_assignment(
        rows, done, now=1900, unavailable_pair_ids=[rows[2]["pair_id"]]
    ) == rows[1]


def test_unavailable_pair_does_not_hide_invalid_source_or_completion_records():
    source = assignment(1)
    second = repeat(source, 2, repeat_source_assignment_id="missing")
    with pytest.raises(ValueError, match="repeat source"):
        next_assignment(
            [source, second], [], now=2000, unavailable_pair_ids=[source["pair_id"]]
        )
    with pytest.raises(ValueError, match="completion assignment_id"):
        next_assignment(
            [source], [completion(assignment(3))], now=2000,
            unavailable_pair_ids=[source["pair_id"]],
        )
