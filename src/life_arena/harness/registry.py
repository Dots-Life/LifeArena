"""Harness catalog and compatibility rules.

A battle selects one harness before its entrants are shuffled.  Both sides
therefore receive the same agent implementation and version; only the model id
changes.  Provider protocol constraints live here instead of leaking into the
web app or the task prompt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class HarnessSpec:
    key: str
    label: str
    blurb: str
    agent: str
    version: str
    #: The protocol this harness speaks natively, as a relay path. ``None`` for
    #: the reference harness, which calls chat/completions itself. Written down
    #: here because it was implicit in three places at once -- which base-url
    #: env var ``installed_agents`` sets, what ``sandbox_model_bridge`` accepts,
    #: and what ``relay_translation`` decides to lower -- and nothing could ask
    #: "which endpoint will this pairing actually hit" without guessing.
    native_protocol: str | None = None
    #: Model-id prefixes the gateway serves on ``native_protocol`` directly.
    #: Anything else is lowered to chat/completions by the relay, so this is
    #: also the line between "forwarded byte for byte" and "translated".
    native_families: tuple[str, ...] = ()
    model_families: tuple[str, ...] = ()
    required_env: tuple[str, ...] = ()
    agent_hosts: tuple[str, ...] = ()
    available: bool = True
    unavailable_reason: str | None = None
    #: Model families for which this CLI hides its tool surface somewhere the
    #: lowering to chat/completions cannot reach, leaving the model with no
    #: tools at all. Measured per model, never derived: which surface a CLI
    #: sends is its own decision and it varies by model.
    untranslatable_model_families: tuple[str, ...] = ()

    def needs_native_route(self, model: str) -> bool:
        """Whether this pairing has no path except the CLI's own protocol."""
        if self.native_protocol is None:
            return False
        bare = model.split("/", 1)[-1]
        return any(
            bare.startswith(prefix) for prefix in self.untranslatable_model_families
        )

    def supports(self, model: str) -> bool:
        """Check the harness protocol, tool representation and available endpoint for this model."""
        if self.model_families:
            bare = model.split("/", 1)[-1]
            if not any(bare.startswith(prefix) for prefix in self.model_families):
                return False
        if (
            self.key != "reference"
            and self._model_is_anthropic_only(model)
            and not self.speaks_natively(model)
        ):
            # A Messages-only model needs an Anthropic client or the reference adapter. It cannot use the chat-completions relay.
            return False
        if not self.needs_native_route(model):
            return True
        # Imported here: the bridge pulls in Harbor, and the registry is read
        # by tooling that has no business paying for that.
        from life_arena.harness.sandbox_model_bridge import gateway_exposes

        try:
            # Never probes: this runs while a page is loading, once per model.
            # ``runner.preflight`` asks the gateway for real when a battle is
            # actually about to spend two sandboxes, and its answer warms the
            # cache this reads.
            return gateway_exposes(self.native_protocol or "", model, probe=False)
        except Exception:  # noqa: BLE001 -- an unroutable model is unsupported
            return False

    @staticmethod
    def _model_is_anthropic_only(model: str) -> bool:
        from life_arena.harness import model_catalog

        return model_catalog.entry_for(model).route.transport == "anthropic_http"

    def why_unsupported(self, model: str) -> str:
        """A reason a person can act on, not "pick something else"."""
        if (
            self.key != "reference"
            and self._model_is_anthropic_only(model)
            and not self.speaks_natively(model)
        ):
            return (
                f"{model} 的供应商只提供 Anthropic /messages 接口，没有 "
                f"chat/completions 可供降级，而 {self.label} 不原生说这个协议。"
                "要么换模型，要么给 relay 加一条 Responses→Anthropic 的翻译路。"
            )
        if not self.needs_native_route(model):
            return f"{self.label} 不支持 {model}。"
        return (
            f"{self.label} 配 {model} 时把工具面藏在 `input` 里，降到 "
            f"chat/completions 会整个丢掉，而**这个部署**的网关没有 "
            f"{self.native_protocol} 可以原样转发。换一个模型即可——"
            f"{self.label} 对其余模型发的是普通 function 工具。"
            "另一种可能是模型网关地址配错了：请确认它指向的网关确实提供 "
            f"{self.native_protocol}，且服务这个模型。"
        )

    def speaks_natively(self, model: str) -> bool:
        """Whether the gateway serves ``model`` on this harness's own protocol.

        A native pairing is forwarded verbatim; a translated one is lowered to
        chat/completions. Claude's signed ``reasoning_details`` only survive the
        first, which is why the distinction is not merely an optimisation.
        """
        if not self.native_protocol:
            return False
        bare = model.split("/", 1)[-1]
        return any(bare.startswith(prefix) for prefix in self.native_families)

    def endpoint_path(self, model: str) -> str:
        """The gateway path a battle on this pairing will actually call.

        Asked by two callers that must not disagree: the relay, deciding
        whether to translate, and the launch preflight, checking that the
        gateway serves that path at all.
        """
        if self.speaks_natively(model):
            return self.native_protocol or ""
        # The reference harness speaks whatever transport the catalog routes
        # the model through. Anthropic-native vendors (provider A/B) serve
        # /messages and nothing else -- probing chat/completions for them
        # would fail a preflight on a pairing that works.
        from life_arena.harness import model_catalog

        if model_catalog.entry_for(model).route.transport == "anthropic_http":
            return "v1/messages"
        return "v1/chat/completions"

    def model_arg(self, model: str) -> str:
        """The provider-native id expected by installed CLI harnesses."""
        if self.key == "reference":
            return model
        return model.split("/", 1)[-1]

    def to_json(self, models: list[str]) -> dict:
        missing = [name for name in self.required_env if not os.environ.get(name)]
        available = self.available and not missing
        reason = self.unavailable_reason
        if missing:
            reason = f"部署缺少：{', '.join(missing)}"
        offered = [model for model in models if self.supports(model)]
        if available and models and not offered:
            # Not "no models matched a filter": this deployment serves nothing
            # this harness can be paired with. Naming the missing endpoint is
            # the difference between a bug report and a ticket the gateway
            # team can act on.
            available = False
            reason = reason or (
                f"本部署没有 {self.label} 能配的模型："
                f"网关缺 {self.native_protocol}，"
                "而这些模型下它的工具面降不到 chat/completions。"
            )
        return {
            "key": self.key,
            "label": self.label,
            "blurb": self.blurb,
            "version": self.version,
            "available": available,
            "unavailable_reason": reason,
            "models": offered,
        }


REFERENCE = HarnessSpec(
    key="reference",
    label="Reference Harness",
    blurb="固定 Bash 工具循环，跨模型家族比较的默认基线。",
    agent="life_arena.harness.reference_agent:CreationReferenceAgent",
    version="5.0",
)

CLAUDE_CODE = HarnessSpec(
    key="claude-code",
    native_protocol="v1/messages",
    native_families=("claude-",),
    label="Claude Code",
    blurb="原生 Claude Code harness，非 Claude 模型经 relay 转换接入。",
    agent="life_arena.harness.installed_agents:ArenaClaudeCode",
    version="2.1.240",
    # Top-level function tools can be translated to a chat-completions request.
    required_env=(),
)

CODEX = HarnessSpec(
    key="codex",
    native_protocol="v1/responses",
    native_families=("gpt-",),
    label="Codex CLI",
    blurb="原生 Codex CLI harness，非 GPT 模型经 relay 转换接入。",
    agent="life_arena.harness.installed_agents:ArenaCodex",
    version="0.149.0",
    # Where native Responses is unavailable, exclude families that put custom tools inside additional_tools. Recheck this mapping when upgrading Codex.
    untranslatable_model_families=("gpt-5.6",),
    # See CLAUDE_CODE: credentials are per model, not per harness.
    required_env=(),
)

HARNESSES = {spec.key: spec for spec in (REFERENCE, CLAUDE_CODE, CODEX)}
DEFAULT_HARNESS = REFERENCE.key


def get(key: str) -> HarnessSpec:
    try:
        return HARNESSES[key]
    except KeyError:
        raise KeyError(
            f"unknown harness {key!r}; choose from {', '.join(HARNESSES)}"
        ) from None
