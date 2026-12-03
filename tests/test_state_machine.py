import pytest

from app.domain.entities import TERMINAL_STATUSES, JobStatus as S
from app.domain.state_machine import TRANSITIONS, can_transition, legal_sources, sources_for


def test_terminal_states_have_no_exits():
    for t in TERMINAL_STATUSES:
        assert TRANSITIONS[t] == frozenset()


def test_every_status_is_covered():
    assert set(TRANSITIONS) == set(S)


def test_a_finished_job_can_never_become_cancelled_or_vice_versa():
    assert not can_transition(S.DONE, S.CANCELLED) and not can_transition(S.CANCELLED, S.DONE)
    assert not can_transition(S.DONE, S.ERROR) and not can_transition(S.ERROR, S.DONE)


def test_guard_sources_for_each_terminal_target():
    assert sources_for(S.DONE) == [S.RUNNING]
    assert sources_for(S.ERROR) == [S.RUNNING]
    assert set(sources_for(S.CANCELLED)) == {S.QUEUED, S.RUNNING}
    assert set(sources_for(S.QUEUED)) == {S.UPLOADING, S.RUNNING}
    assert sources_for(S.RUNNING) == [S.QUEUED]


def test_legal_sources_can_be_narrowed_but_never_widened():
    assert legal_sources(S.CANCELLED, [S.QUEUED]) == [S.QUEUED]
    assert legal_sources(S.CANCELLED, [S.QUEUED, S.DONE]) == [S.QUEUED]   # DONE->CANCELLED is illegal, dropped
    with pytest.raises(ValueError):
        legal_sources(S.DONE, [S.QUEUED])                                  # asking for an impossible move is a bug


def test_cancelling_an_unstarted_upload_is_not_a_legal_move():
    assert not can_transition(S.UPLOADING, S.CANCELLED)
