"""Exercise the shared lifecycle without spending model or sandbox time."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, VerifierConfig
from life_arena.core.execution_profile import SchedulerProfile
from life_arena.runtime import execution, recovery
from life_arena.runtime.identity import ModelIdentity
from life_arena.runtime.plan import RunPlan, compile_trial_plan


@pytest.fixture
def plan(tmp_path):
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests/test.sh").write_text("true\n")
    (task / "instruction.md").write_text("Offline lifecycle probe")
    (task / "task.toml").write_text(
        '[environment]\ndocker_image="fixture:fixed"\nbuild_timeout_sec=10\n'
        "[agent]\ntimeout_sec=5\n[verifier]\ntimeout_sec=3\n"
    )
    trial = compile_trial_plan(
        task,
        task_id="probe",
        harness="oracle",
        model=ModelIdentity(
            alias="new-model", name="fresh-name", api_model="wire-name"
        ),
        agent=AgentConfig(name="oracle", override_setup_timeout_sec=2),
        environment=EnvironmentConfig(
            import_path="life_arena.environments.docker:ArenaDockerEnvironment"
        ),
        verifier=VerifierConfig(),
    )
    return RunPlan(
        output_dir=str(tmp_path / "run"),
        trials=[trial],
        scheduler=SchedulerProfile(
            workers=1, trials_per_worker=1, max_attempts=1, export_concurrency=1
        ),
    )


def test_deadline_uses_resolved_agent_and_verifier_budgets(plan):
    original = plan.trials[0]
    assert (
        original.timeout_sec == 620
    )  # build + setup + agent + verifier + cleanup allowance
    agent = original.trial.agent.model_copy(update={"override_timeout_sec": 20})
    rebuilt = compile_trial_plan(
        original.trial.task.path,
        task_id="probe",
        harness="oracle",
        model=original.model,
        agent=agent,
        environment=original.trial.environment,
        verifier=VerifierConfig(override_timeout_sec=7),
    )
    assert rebuilt.timeout_sec == 639
    with pytest.raises(ValueError, match="below phase budget"):
        compile_trial_plan(
            original.trial.task.path,
            task_id="probe",
            harness="oracle",
            model=original.model,
            agent=agent,
            environment=original.trial.environment,
            timeout_sec=1,
        )


def test_presentation_uses_same_accepted_attempt_as_recovery(plan):
    from life_arena.runtime.paths import selected_trials, trial_files

    root = Path(plan.output_dir)
    execution.atomic_json(
        root / "run-manifest.json", {"execution_plan": plan.document()}
    )
    for name, created, state in [
        ("passed", "2026-01-01", "completed"),
        ("later-failed", "2026-01-02", "failed"),
    ]:
        directory = root / "trials" / name
        execution.atomic_json(
            directory / "execution-manifest.json",
            {
                **plan.trials[0].manifest,
                "plan_index": 0,
                "repeat_index": 0,
                "trial_id": name,
                "created_at": created,
            },
        )
        execution.atomic_json(directory / "execution-result.json", {"state": state})
        if state == "completed":
            execution.atomic_json(
                directory / "postprocess-result.json", {"state": "passed"}
            )
        else:
            (directory / "exception.txt").write_text("old failed attempt")
    assert selected_trials(root) == [root / "trials/passed"]
    assert list(trial_files(root, "exception.txt")) == []
    assert recovery.ledger(root)["items"][0]["path"] == str(root / "trials/passed")


def test_live_presentation_does_not_weaken_strict_recovery(plan):
    from life_arena.runtime.paths import selected_trials

    root = Path(plan.output_dir)
    execution.atomic_json(
        root / "run-manifest.json", {"execution_plan": plan.document()}
    )
    (root / "trials/not-yet-written").mkdir(parents=True)
    assert selected_trials(root) == []
    with pytest.raises(ValueError, match="without ownership manifest"):
        recovery.ledger(root)


def _failed_attempt(root, plan, name, created, exception, cc_reason=None):
    directory = root / "trials" / name
    execution.atomic_json(
        directory / "execution-manifest.json",
        {
            **plan.trials[0].manifest,
            "plan_index": 0,
            "repeat_index": 0,
            "trial_id": name,
            "created_at": created,
        },
    )
    execution.atomic_json(
        directory / "execution-result.json",
        {"state": "failed", "exception_info": {"exception_type": exception}},
    )
    if cc_reason:
        (directory / "agent").mkdir()
        (directory / "agent/claude-code.txt").write_text(
            json.dumps({"type": "result", "terminal_reason": cc_reason}, separators=(",", ":"))
            + "\n"
        )


@pytest.mark.parametrize(
    "exception,cc_reason,rerun",
    [
        ("AgentTimeoutError", None, False),
        ("OutputTokenExceededError", None, False),
        ("ContextWindowExceededError", None, False),
        ("NonZeroAgentExitCodeError", "max_turns", False),
        ("NonZeroAgentExitCodeError", "blocking_limit", False),
        ("NonZeroAgentExitCodeError", None, True),
        ("NonZeroAgentExitCodeError", "api_error", True),
        ("AgentTimeoutError", "api_error", True),
        ("SandboxReadyTimeoutException", None, True),
    ],
)
def test_recovery_does_not_rerun_a_budget_stop(plan, exception, cc_reason, rerun):
    root = Path(plan.output_dir)
    execution.atomic_json(root / "run-manifest.json", {"execution_plan": plan.document()})
    _failed_attempt(root, plan, "only", "2026-01-01", exception, cc_reason)
    work = recovery.ledger(root)
    assert (work["jobs"] == [(0, 0)]) is rerun
    assert (work["items"][0]["state"] == "budget_exhausted") is not rerun


def test_budget_stop_is_kept_over_a_later_infra_failure(plan):
    root = Path(plan.output_dir)
    execution.atomic_json(root / "run-manifest.json", {"execution_plan": plan.document()})
    _failed_attempt(root, plan, "timed-out", "2026-01-01", "AgentTimeoutError")
    _failed_attempt(root, plan, "sandbox-lost", "2026-01-02", "SandboxReadyTimeoutException")
    work = recovery.ledger(root)
    assert work["jobs"] == []
    assert work["items"][0]["path"] == str(root / "trials/timed-out")


@pytest.mark.parametrize(
    "exception,attempts",
    [("AgentTimeoutError", 1), ("SandboxReadyTimeoutException", 3), ("ArchiveCollectionError", 1)],
)
def test_worker_retries_infra_failures_but_not_budget_stops(plan, monkeypatch, exception, attempts):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from harbor.models.trial.result import ExceptionInfo
    from harbor.trial.queue import TrialQueue

    async def submit(self, config):
        return SimpleNamespace(
            exception_info=ExceptionInfo(
                exception_type=exception,
                exception_message="",
                exception_traceback="",
                occurred_at=datetime.now(timezone.utc),
            )
        )

    monkeypatch.setattr(TrialQueue, "submit", submit)
    monkeypatch.setattr(
        execution, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(max_workers=1)
    )
    plan = plan.model_copy(
        update={"scheduler": plan.scheduler.model_copy(update={"max_attempts": 3})}
    )
    asyncio.run(asyncio.wait_for(execution.run_worker(plan, [(0, 0)], 0), timeout=10))
    assert len(list((Path(plan.output_dir) / "trials").iterdir())) == attempts


@pytest.mark.parametrize("completed,expected_attempts", [(True, 1), (False, 3)])
def test_verifier_failure_does_not_repeat_completed_model(plan, monkeypatch, completed, expected_attempts):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from harbor.models.trial.result import ExceptionInfo
    from harbor.trial.queue import TrialQueue
    async def submit(self, config):
        agent = Path(config.trials_dir) / config.trial_name / "agent"
        agent.mkdir(parents=True, exist_ok=True)
        (agent / "claude-code.txt").write_text(json.dumps({
            "type": "result", "is_error": not completed,
            "terminal_reason": "completed" if completed else "api_error",
            "subtype": "success",
        }, separators=(",", ":")) + "\n")
        return SimpleNamespace(exception_info=ExceptionInfo(
            exception_type="SandboxReadyTimeoutException", exception_message="verifier unavailable",
            exception_traceback="", occurred_at=datetime.now(timezone.utc)))
    monkeypatch.setattr(TrialQueue, "submit", submit)
    monkeypatch.setattr(execution, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(max_workers=1))
    plan = plan.model_copy(update={"scheduler": plan.scheduler.model_copy(update={"max_attempts": 3})})
    asyncio.run(asyncio.wait_for(execution.run_worker(plan, [(0, 0)], 0), timeout=10))
    assert len(list((Path(plan.output_dir) / "trials").iterdir())) == expected_attempts


def test_ledger_protects_model_completed_before_verifier_failure(plan):
    root = Path(plan.output_dir)
    execution.atomic_json(root / "run-manifest.json", {"execution_plan": plan.document()})
    _failed_attempt(root, plan, "model-done", "2026-01-01", "SandboxReadyTimeoutException")
    agent = root / "trials/model-done/agent"
    agent.mkdir()
    (agent / "claude-code.txt").write_text(
        '{"type":"result","is_error":false,"terminal_reason":"completed"}\n')
    _failed_attempt(root, plan, "later-failure", "2026-01-02", "SandboxApiException")
    work = recovery.ledger(root)
    assert work["jobs"] == []
    assert work["verification_pending"] == [str(root / "trials/model-done")]
    assert work["items"][0]["state"] == "verification_pending"


def test_archive_loss_is_not_retried_without_native_evidence(plan):
    root = Path(plan.output_dir)
    execution.atomic_json(root / "run-manifest.json", {"execution_plan": plan.document()})
    _failed_attempt(root, plan, "archive-lost", "2026-01-01", "ArchiveCollectionError")
    _failed_attempt(root, plan, "later-failure", "2026-01-02", "SandboxApiException")
    work = recovery.ledger(root)
    assert work["jobs"] == []
    assert work["archive_pending"] == [str(root / "trials/archive-lost")]
    assert work["items"][0]["state"] == "archive_pending"
