"""travel_planning: a domain for installed harnesses whose tools come over MCP.

What can be asserted without a sandbox: the entrant reads the task author's
brief byte for byte, the reference harness refuses the domain instead of
running it with another domain's tools, the verifier's verdicts, and that the
places naming the dots tools and the tool scripts agree with each other.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from life_arena.domains import registry
from life_arena.domains.travel_planning import verify
from life_arena.environments.docker import _PREPARE_TOOLS, ArenaDockerEnvironment
from life_arena.harness import prompts
from life_arena.webapp import runner
from life_arena.webapp.store import Store

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tasks/_templates/travel_planning"
PROMPT_SHA256 = "fd8ef73bba6de2d716aff4c7f2a702292e100c02b2e7a92cf5b8b84b598070a8"
#: The brief proper, after the five-line note on the tools.
BODY_SHA256 = "d1803248ef587809f36db7e5f5290d7ef04a020b3ff07a4f0dfd78333dd0bf8c"


def test_the_entrant_reads_the_task_author_s_brief_byte_for_byte():
    """A reworded brief is a different task, so the bytes are pinned."""
    text = prompts.build_installed_harness_template(domain="travel_planning")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == PROMPT_SHA256
    *note, body = text.split("\n", 5)
    assert note[0].startswith("可用的通用外部信息工具")
    assert hashlib.sha256(body.removeprefix("\n").encode("utf-8")).hexdigest() == BODY_SHA256
    assert text.count("{{ instruction }}") == 1


def test_the_reference_harness_refuses_the_domain():
    """It has no toolset or system prompt for travel; another domain's would run."""
    with pytest.raises(ValueError, match="installed harnesses only"):
        registry.tools("travel_planning")
    with pytest.raises(ValueError, match="installed harnesses only"):
        prompts.build_system_prompt(domain="travel_planning")


def _page(path: Path, size=(1080, 1440)) -> None:
    Image.new("RGB", size, "white").save(path, format="PNG")


@pytest.fixture
def delivered(tmp_path):
    out = tmp_path / "output"
    (out / "source").mkdir(parents=True)
    _page(out / "final.png")
    _page(out / "page_01.png")
    _page(out / "page_02.png")
    (out / "plan.md").write_text("# 测试输出-TR\n", encoding="utf-8")
    (out / "sources.json").write_text(json.dumps([
        {"url": "https://example.com/a", "title": "栈桥", "accessed_at": "2026-11-03"},
    ]), encoding="utf-8")
    (out / "source/final.html").write_text("<html></html>", encoding="utf-8")
    return out


def test_a_complete_delivery_passes(delivered):
    result = verify.verify(delivered)
    assert result["rewards"] == {"export_success": 1.0}
    assert result["details"]["pages"] == ["page_01.png", "page_02.png"]


@pytest.mark.parametrize("break_it, expected", [
    (lambda out: (out / "plan.md").unlink(), "plan.md"),
    (lambda out: (out / "plan.md").write_text(" \n"), "plan.md"),
    (lambda out: (out / "sources.json").write_text("[]"), "sources.json"),
    (lambda out: (out / "sources.json").write_text('[{"url": "https://example.com"}]'), "sources.json"),
    (lambda out: [p.unlink() for p in out.glob("page_*.png")], "detail page"),
    (lambda out: _page(out / "page_01.png", (1080, 400)), "page_01.png"),
    (lambda out: (out / "final.png").write_bytes(b"not a png"), "final.png"),
    (lambda out: (out / "source/final.html").unlink(), "source/"),
])
def test_each_missing_part_fails_the_delivery(delivered, break_it, expected):
    """A missing plan or source list must zero export_success."""
    break_it(delivered)
    result = verify.verify(delivered)
    assert result["rewards"] == {"export_success": 0.0}
    assert any(expected in e for e in result["details"]["errors"]), result


def test_the_verifier_writes_where_harbor_reads(delivered, tmp_path):
    report = tmp_path / "logs/reward.json"
    assert verify.main(["--output-dir", str(delivered), "--report", str(report),
                        "--constraints", "@/tests/constraints.json"]) == 0
    assert json.loads(report.read_text()) == {"export_success": 1.0}
    assert (report.parent / "verifier_details.json").is_file()


def _dots_enabled(args: list[str]) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == "--enable"]


def test_the_dots_server_and_its_probe_enable_the_same_tools():
    """The server trusts a probe report only for exactly its own --enable set
    and otherwise shows no dots tool at all, so a drift here is silent."""
    config = tomllib.loads((TEMPLATE / "task.toml").read_text("utf-8"))
    servers = {s["name"]: s for s in config["environment"]["mcp_servers"]}
    served = _dots_enabled(servers["life-dots"]["args"])
    script = (TEMPLATE / "environment/bin/arena-prepare-tools").read_text("utf-8")
    probed = re.findall(r"--enable (\w+)", script)
    assert served == probed == sorted(served)
    report = servers["life-dots"]["args"][servers["life-dots"]["args"].index("--report") + 1]
    assert f"--report {report}" in script






def test_the_keys_come_from_the_host_and_are_never_written_into_the_task():
    """harbor resolves ${VAR} from the launching process; a literal key here
    would be committed and copied into every task directory."""
    env = tomllib.loads((TEMPLATE / "task.toml").read_text("utf-8"))["environment"]["env"]
    assert env["SERPERDEV_TOKEN"] == "${SERPERDEV_TOKEN}"
    assert env["JINA_TOKEN"] == "${JINA_TOKEN}"


def test_a_brief_without_uploads_does_not_point_at_an_empty_directory(tmp_path):
    task_dir = runner.create_task(
        Store(tmp_path / "store"), task_id="TR003", domain_key="travel_planning",
        brief="测试输入-TR", uploads=[], harness="claude-code", sandbox="docker",
        image="registry.test/travel:fixed", allow_empty_assets=True,
    )
    assert (task_dir / "instruction.md").read_text("utf-8") == "测试输入-TR\n"
    assert hashlib.sha256((task_dir / "harness_prompt.j2").read_bytes()).hexdigest() == PROMPT_SHA256
    # Harbor copies a prebuilt-image environment/ without a Dockerfile into the
    # workdir, in front of the entrant.
    for directory in ("environment", "tests"):
        assert (task_dir / directory / "Dockerfile").read_text("utf-8") == "FROM registry.test/travel:fixed\n"
    config = tomllib.loads((task_dir / "task.toml").read_text("utf-8"))
    assert config["environment"]["docker_image"] == "registry.test/travel:fixed"
    assert config["environment"]["network_mode"] == "public"
    # The template ships six hours; Docker's own budget is a tool timeout above
    # it, and the launcher never shortens the agent's kill.
    from life_arena.runtime.defaults import BACKEND_TIMEOUTS

    assert config["agent"]["timeout_sec"] == BACKEND_TIMEOUTS["docker"]["agent_timeout_sec"]


def test_a_template_s_own_dockerfile_is_not_replaced(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    (task_dir / "environment/Dockerfile").write_text("FROM own\n")
    (task_dir / "task.toml").write_text('[environment]\ncpus = 1\n')
    runner._apply_prebuilt_images(task_dir, "docker", "travel_planning", "registry.test/travel:fixed")
    assert (task_dir / "environment/Dockerfile").read_text() == "FROM own\n"
    assert (task_dir / "tests/Dockerfile").read_text() == "FROM registry.test/travel:fixed\n"


def test_tool_preparation_is_skipped_where_a_domain_ships_none():
    result = subprocess.run(["sh", "-c", _PREPARE_TOOLS], env={"PATH": "/usr/bin:/bin"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _docker_environment(exec_):
    """An ArenaDockerEnvironment that never talks to a Docker daemon."""
    import logging

    env = ArenaDockerEnvironment.__new__(ArenaDockerEnvironment)
    env.session_id = "session"
    env.logger = logging.getLogger("test")
    env.exec = exec_
    return env


def test_tools_are_prepared_once_the_container_is_up(monkeypatch):
    """Harbor's start brings the container up; the agent is set up after
    start returns, so preparing at the end of start is before the agent."""
    from harbor.environments.docker.docker import DockerEnvironment

    calls = []

    async def harbor_start(self, force_build):
        calls.append(("start", force_build))

    async def exec_(command, **kwargs):
        calls.append(("exec", command, kwargs["user"]))
        return SimpleNamespace(return_code=0, stdout="life-dots: 7 tools", stderr="")

    monkeypatch.setattr(DockerEnvironment, "start", harbor_start)
    env = _docker_environment(exec_)
    asyncio.run(env.start(force_build=True))
    assert calls == [("start", True), ("exec", _PREPARE_TOOLS, "root")]


def test_the_docker_backend_runs_the_preparing_environment():
    from life_arena.evaluation.config import DOCKER_ENVIRONMENT
    from life_arena.runtime.defaults import SANDBOX_BACKENDS

    path = "life_arena.environments.docker:ArenaDockerEnvironment"
    assert SANDBOX_BACKENDS["docker"]["import_path"] == DOCKER_ENVIRONMENT == path


def test_a_broken_preparation_fails_the_sandbox():
    async def exec_(command, **kwargs):
        assert kwargs["user"] == "root"
        return SimpleNamespace(return_code=1, stdout="", stderr="KeyError: 'JINA_TOKEN'")

    env = _docker_environment(exec_)
    with pytest.raises(RuntimeError, match="arena-prepare-tools failed"):
        asyncio.run(env._prepare_domain_tools())


def test_external_environment_tool_paths_match_the_task_contract():
    config = tomllib.loads((TEMPLATE / "task.toml").read_text("utf-8"))
    for server in config["environment"]["mcp_servers"]:
        script = server["args"][0]
        assert script.startswith("/opt/travel/mcp/"), script
    # The web tools read the key file arena-prepare-tools writes.
    script = (TEMPLATE / "environment/bin/arena-prepare-tools").read_text("utf-8")
    for name in ("life-web-search", "life-web-read"):
        args = next(s["args"] for s in config["environment"]["mcp_servers"] if s["name"] == name)
        key_file = args[args.index("--credential-file") + 1]
        assert key_file == "/tmp/life-web/credentials.json"
        assert f"> {key_file}" in script

def test_template_declares_the_external_skills_directory():
    config = tomllib.loads((TEMPLATE / "task.toml").read_text("utf-8"))
    assert config["environment"]["skills_dir"] == "/opt/travel/skills"
