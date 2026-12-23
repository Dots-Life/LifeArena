import asyncio
import base64
import json
import pathlib
from types import SimpleNamespace

from life_arena.harness import sandbox_model_bridge as bridge


def test_path_variants_are_normalised_to_native_upstream():
    assert bridge._normalise_path("v1/messages") == "v1/messages"
    assert bridge._normalise_path("v1/v1/messages") == "v1/messages"
    assert bridge._normalise_path("responses") == "v1/responses"
    assert bridge._normalise_path("chat/completions") is None


def test_bridge_refuses_model_switch_before_calling_upstream(monkeypatch):
    monkeypatch.setenv("LIFE_ARENA_MODEL_API_KEY", "secret")
    request = {
        "path": "v1/messages",
        "headers": {"content-type": "application/json"},
        "body": base64.b64encode(
            json.dumps({"model": "claude-opus-5"}).encode()
        ).decode(),
    }
    response = bridge._call_upstream(request, "claude-sonnet-5")
    assert response["status"] == 403


def test_upstream_does_not_duplicate_v1(monkeypatch):
    monkeypatch.setenv("LIFE_ARENA_MODEL_BASE_URL", "https://gateway.test/v1")
    assert (
        bridge._upstream_url("v1/responses", "claude-opus-5")
        == "https://gateway.test/v1/responses"
    )


def test_each_model_reaches_the_gateway_its_route_names(monkeypatch):
    """Without a run-config profile, the catalog route decides endpoint and key.

    The bridge used to send every request to one hard-coded gateway, so a model
    routed elsewhere was rejected by a gateway that simply does not host it --
    surfaced as a 502 that looked like an outage rather than a routing bug.
    """
    from life_arena.harness import model_catalog

    monkeypatch.setenv("LIFE_ARENA_MODEL_BASE_URL", "https://default.test/v1")
    monkeypatch.setenv("LIFE_ARENA_MODEL_API_KEY", "default-key")
    monkeypatch.setenv("OTHER_BASE_URL", "https://other.test/v1")
    monkeypatch.setenv("OTHER_API_KEY", "other-key")
    other = model_catalog.ModelRoute(
        key="other", api_base_env="OTHER_BASE_URL", api_key_env="OTHER_API_KEY")
    real_entry_for = model_catalog.entry_for
    monkeypatch.setattr(
        model_catalog, "entry_for",
        lambda name: (model_catalog.ModelEntry(model=name, route=other)
                      if name == "openai/other-model" else real_entry_for(name)))

    assert bridge._upstream_base("some-model") == "https://default.test/v1"
    assert bridge._upstream_key("some-model") == "default-key"
    assert bridge._upstream_base("other-model") == "https://other.test/v1"
    assert bridge._upstream_key("other-model") == "other-key"


def test_a_model_is_refused_when_its_credential_is_missing(monkeypatch):
    """A missing credential must be a clean 503, not a call with an empty key."""
    monkeypatch.delenv("LIFE_ARENA_MODEL_API_KEY", raising=False)
    request = {
        "path": "v1/messages",
        "headers": {},
        "body": base64.b64encode(
            json.dumps({"model": "qwen3.5-397b-a17b"}).encode()).decode(),
    }
    assert bridge._call_upstream(request, "qwen3.5-397b-a17b")["status"] == 503

def _server(monkeypatch, **env):
    """Import the sandbox-side relay with a given injected environment.

    It reads its configuration at import time, the way it really starts, so a
    fresh import is the only honest way to exercise a mode.
    """
    import importlib

    for name in ("MODE", "MODEL", "API_MODEL", "UPSTREAM", "KEY"):
        monkeypatch.delenv(f"LIFE_ARENA_RELAY_{name}", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(f"LIFE_ARENA_RELAY_{name}", value)
    from life_arena.harness import sandbox_relay_server

    return importlib.reload(sandbox_relay_server)


def test_direct_mode_still_refuses_a_model_the_side_does_not_hold(monkeypatch):
    """The lease check moved into the sandbox; it must not have been lost.

    This is the invariant behind "the only difference is the model", and in
    direct mode the host never sees the request, so nothing else can enforce
    it.
    """
    server = _server(monkeypatch, MODE="direct", MODEL="claude-sonnet-5")
    body = json.dumps({"model": "claude-opus-5"}).encode()
    assert server._leased_model(body) == "claude-opus-5"
    assert server.EXPECTED_MODEL == "claude-sonnet-5"


def test_requests_without_a_model_are_forwarded_not_rejected(monkeypatch):
    """Token counting carries no model, and 404ing it changed harness behaviour.

    The old relay allowed two exact paths, so /v1/messages/count_tokens came
    back 404 and Claude Code silently fell back to estimating its own context.
    """
    server = _server(monkeypatch, MODE="direct", MODEL="claude-sonnet-5")
    assert server._leased_model(json.dumps({"messages": []}).encode()) is None
    assert server._leased_model(b"not json") is None


def test_relay_env_keeps_the_credential_out_of_pull_mode(monkeypatch):
    """Pull mode calls the gateway from the host, so the sandbox has no use for a key.

    Shipping one anyway would put a long-lived credential in a third-party US
    cloud for no gain.
    """
    monkeypatch.setenv("LIFE_ARENA_MODEL_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("LIFE_ARENA_MODEL_API_KEY", "secret")
    relay = bridge.SandboxModelBridge.__new__(bridge.SandboxModelBridge)
    relay.model = "claude-sonnet-5"

    relay.mode = "pull"
    assert not any("KEY" in item for item in relay._relay_env())

    relay.mode = "direct"
    assert "LIFE_ARENA_RELAY_KEY=secret" in relay._relay_env()


class _PublishFailsEnvironment:
    """上传响应时炸，模拟宿主 /tmp 满（ENOSPC）那一刻。"""

    def __init__(self):
        self.execs = []

    async def upload_file(self, *_args, **_kwargs):
        raise OSError(28, "No space left on device")

    async def download_file(self, _remote, local, **_kwargs):
        local.write_text(json.dumps({"path": "/v1/messages", "body": {}}),
                         encoding="utf-8")

    async def exec(self, command, **_kwargs):
        self.execs.append(command)
        return SimpleNamespace(stdout="", stderr="", return_code=0)


def test_pump_survives_a_failure_while_publishing(tmp_path, monkeypatch):
    async def _fake_translated(_request, _model):
        return {"status": 200, "content_type": "application/json", "body": ""}

    monkeypatch.setattr(bridge, "_call_translated", _fake_translated)
    relay = bridge.SandboxModelBridge(_PublishFailsEnvironment(), "fixture", relay_root=tmp_path)
    asyncio.run(relay._handle("abc"))
    assert not (pathlib.Path(relay._temporary.name) / "request-abc").exists()
    asyncio.run(relay.__aexit__(None, None, None))
    assert not list(tmp_path.iterdir())


def test_pump_replays_only_the_first_reply_until_exit(tmp_path, monkeypatch):
    calls, uploads = [], []
    reply = {"status": 200, "content_type": "application/json", "body": "e30="}

    async def _fake_translated(request, model):
        calls.append((request, model))
        return reply

    class _Ok(_PublishFailsEnvironment):
        async def upload_file(self, source, _target):
            uploads.append(json.loads(source.read_text()))

    monkeypatch.setattr(bridge, "_call_translated", _fake_translated)

    async def run():
        relay = bridge.SandboxModelBridge(_Ok(), "fixture", relay_root=tmp_path)
        name = "a" * 32 + ".json"
        try:
            await asyncio.gather(relay._handle(name), relay._handle(name))
            assert len(calls) == 1
            assert uploads == [reply, reply]
            files = [p for p in tmp_path.rglob("*") if p.is_file()]
            assert files == [pathlib.Path(relay._temporary.name) / ".replies" / name]
        finally:
            await relay.__aexit__(None, None, None)
        assert not list(tmp_path.iterdir())

    asyncio.run(run())
