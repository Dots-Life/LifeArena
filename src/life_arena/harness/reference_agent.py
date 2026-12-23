"""CreationReferenceAgent -- the fixed harness every Model Track model shares.

It is deliberately boring: receive instruction, offer tools, call the model,
run the tool it asked for, hand back the observation, repeat until the model
stops or a budget runs out. No planner, no critic, no reflection loop, no
model-specific memory. Everything that could differ between models lives in
ModelAdapter (provider mechanics) or in the task (creative brief).

It is an *external* Harbor agent: the loop runs on the host and reaches into
the sandbox through ``environment.exec``. Two consequences worth stating,
because both are requirements rather than accidents:

  * model credentials never enter the container the model can drive;
  * the tool protocol is one command in, one JSON object out, so this works on
    any sandbox backend that can run a command -- no ports, no compose sidecar.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.agent import Agent as ATIFAgent
from harbor.models.trajectories.content import ContentPart, ImageSource
from harbor.models.trajectories.final_metrics import FinalMetrics
from harbor.models.trajectories.metrics import Metrics
from harbor.models.trajectories.observation import Observation, ObservationResult
from harbor.models.trajectories.step import Step
from harbor.models.trajectories.tool_call import ToolCall
from harbor.models.trajectories.trajectory import Trajectory

from life_arena.core import sandbox_manifest
from life_arena.core.arena_budget import OUTPUT_TOKENS_PER_TURN
from life_arena.domains import registry as domain_registry
from life_arena.harness.budget import Budget, BudgetTracker
from life_arena.harness.model_adapter import (
    POLICY_TRANSPORTS,
    ModelAdapter,
    ModelCallError,
    ModelConfig,
    ToolCallRequest,
)
from life_arena.harness.prompts import (
    SYSTEM_PROMPT_VERSION,
    build_system_prompt,
    domain_prompt,
)

AGENT_VERSION = "0.3.0"

WORKDIR = "/work"

#: Tool result payloads larger than this are truncated before going to the
#: model. A full inspect_timeline on a 50-clip project would otherwise crowd
#: out the images.
MAX_OBSERVATION_CHARS = 6000
# A visual observation belongs in model context, not in a file-transfer
# benchmark. Refuse giant originals and let the entrant create the preview it
# actually wants to inspect.
MAX_IMAGE_BYTES = 8 * 1024 * 1024

#: What the gateway will still accept once base64 has grown the payload by a
#: third. Kept well under the 5 MB wall so a re-encode never lands on it.
GATEWAY_IMAGE_BYTES = 3 * 1024 * 1024


def _shrink_image_for_gateway(path: "Path") -> None:
    """Re-encode in place when the file would bust the gateway's base64 cap.

    Takes no logger on purpose: it is called from the image-fetch path, which
    tests drive on a bare agent instance, and a helper that needs the object
    fully built to shrink a file is a helper that fails where it is needed.
    """
    import logging as _logging

    logger = _logging.getLogger(__name__)
    try:
        if path.stat().st_size <= GATEWAY_IMAGE_BYTES:
            return
        from PIL import Image

        with Image.open(path) as img:
            img.load()
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            for scale, quality in ((1568, 85), (1568, 70), (1024, 70), (768, 60)):
                copy = img.copy()
                copy.thumbnail((scale, scale))
                copy.save(path, format="JPEG", quality=quality)
                if path.stat().st_size <= GATEWAY_IMAGE_BYTES:
                    return
    except Exception as exc:  # noqa: BLE001 -- 缩不动就按原样发
        logger.warning("could not shrink %s: %s", path, exc)
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 32 * 1024 * 1024
#: How many consecutive infrastructure hiccups to absorb before giving up. Both
#: are retries of the *same* turn, so they cost budget without advancing; a
#: couple of attempts covers a flaky gateway without burning a whole run.
MAX_EMPTY_REPLIES = 2
MAX_TRUNCATIONS = 2


def _as_bool(value: Any) -> bool:
    """``--ak`` 传进来的都是字符串，"false" 不能当真。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_list_arg(value: Any) -> Any:
    """Decode array arguments that the model serialized as JSON strings."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return value
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return value
    return parsed if isinstance(parsed, list) else value

# Bound consecutive environment failures separately from tool errors.
MAX_ENV_FAILURES = 3


class CreationReferenceAgent(BaseAgent):
    """Fixed reference harness for open-ended creation tasks."""


    #: 类级默认值，不是只在 __init__ 里设：测试用 object.__new__ 构造这个类
    #: （tests/test_environment_failure.py:80），绕过 __init__ 的属性在那里
    #: 会 AttributeError。默认关，含义见 __init__ 里那段长注释。
    _merge_tool_results: bool = False

    SUPPORTS_ATIF = True
    SUPPORTS_RESUME = False

    def __init__(
        self,
        *args: Any,
        api_base: str | None = None,
        api_key_env: str = "LIFE_ARENA_MODEL_API_KEY",
        transport: str = "litellm",
        temperature: float = 1.0,
        request_timeout_sec: int = 300,
        #: 把工具结果和图合并成一条 user 消息，不发 role=tool。见 _append_observations。
        merge_tool_results_into_user: bool = False,
        max_retries: int = 2,
        max_steps: int | None = None,
        wall_clock_sec: float = 2400.0,
        tool_timeout_sec: int = 600,
        max_output_tokens: int = OUTPUT_TOKENS_PER_TURN,
        max_images_per_observation: int = 4,
        max_total_images: int = 40,
        max_total_audio: int = 6,
        max_total_video: int = 4,
        native_audio_observations: bool = False,
        native_video_observations: bool = False,
        keep_recent_image_observations: int = 3,
        keep_recent_text_observations: int = 12,
        toolset_profile: str = "bash",
        system_prompt_extra_path: str | None = None,
        system_prompt_replace_path: str | None = None,
        model_policy: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError("CreationReferenceAgent requires --model")
        if model_policy is not None:
            # run.yaml 写了模型配置：地址、key 和发法都按它来，不查自带的模型目录。
            # 只接 GPT 和 Claude，开源模型照旧走模型目录。
            profile = model_policy["profile"]
            transport = POLICY_TRANSPORTS.get(profile.get("protocol"))
            if transport is None:
                raise ValueError(
                    "reference reads a run.yaml model only for openai_responses or "
                    "anthropic_messages; other models use the catalog route")
            api_base, api_key_env = profile["endpoint"], profile["credential"]["env"]

        self.budget = Budget(
            max_steps=None if max_steps is None else int(max_steps),
            wall_clock_sec=float(wall_clock_sec),
            tool_timeout_sec=int(tool_timeout_sec),
            max_output_tokens=int(max_output_tokens),
            max_images_per_observation=int(max_images_per_observation),
            max_total_images=int(max_total_images),
            max_total_audio=int(max_total_audio),
            max_total_video=int(max_total_video),
            keep_recent_image_observations=int(keep_recent_image_observations),
            keep_recent_text_observations=int(keep_recent_text_observations),
        )
        self.model_config = ModelConfig(
            model=self.model_name,
            api_base=api_base,
            api_key_env=api_key_env,
            transport=transport,
            temperature=float(temperature),
            request_timeout_sec=int(request_timeout_sec),
            max_retries=int(max_retries),
            model_policy=model_policy,
        )
        self.toolset_profile = toolset_profile
        self.system_prompt_extra_path = system_prompt_extra_path
        self.system_prompt_replace_path = system_prompt_replace_path
        # Which domain this is comes from ARENA_DOMAIN, set on this subprocess
        # by the launcher. The harness deliberately names no domain itself: it
        # used to import the video toolset directly, which made the one piece
        # that is supposed to be identical across domains depend on one of them.
        self.domain = domain_registry.current()
        self.toolset = domain_registry.tools(self.domain).profile(toolset_profile)
        self.native_audio_observations = bool(native_audio_observations)
        self.native_video_observations = bool(native_video_observations)
        self._tool_definitions = self._build_tool_definitions()
        schema = json.dumps(
            self._tool_definitions, sort_keys=True, separators=(",", ":")
        )
        self._tool_schema_fingerprint = hashlib.sha256(schema.encode()).hexdigest()[:16]
        self.adapter = ModelAdapter(self.model_config)
        self._images_dir = Path(self.logs_dir) / "images"
        self._media_dir = Path(self.logs_dir) / "media"
        self._sent_media: list[dict[str, Any]] = []
        self._steps: list[Step] = []
        self._stop_reason = "unknown"
        #: Machine-readable counterpart of _stop_reason. The arena needs to know
        #: whose fault a non-result was: only outcomes the model could have
        #: changed belong in a leaderboard. "model_finished" is refined into
        #: completed/gave_up by whoever can see whether the artifact exists.
        self._outcome = "infra_failed"
        #: Consecutive failed execs, and the last one's text. Reset by any exec
        #: that reaches the sandbox at all, including one that runs a command
        #: and gets a non-zero exit -- that is the sandbox working.
        self._env_failures = 0
        # Combine tool outputs and images into one user message when the downstream format requires alternating roles.
        self._merge_tool_results = _as_bool(merge_tool_results_into_user)
        self._last_env_error = ""

    # -- Harbor plumbing ---------------------------------------------------

    def _build_tool_definitions(self) -> list[dict[str, Any]]:
        """Expose native media fields only in a fixed track that enables them."""
        definitions = copy.deepcopy(self.toolset.as_openai_tools())
        for definition in definitions:
            properties = definition["function"]["parameters"].get("properties", {})
            if self.native_audio_observations:
                properties["audio_paths"] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional absolute WAV or MP3 paths to return as native audio "
                        "observations after the command."
                    ),
                }
            if self.native_video_observations:
                properties["video_paths"] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional absolute MP4 or WebM paths to return as native video "
                        "observations after the command."
                    ),
                }
        return definitions

    @staticmethod
    def name() -> str:
        return "creation-reference"

    def version(self) -> str | None:
        return AGENT_VERSION

    async def setup(self, environment: BaseEnvironment) -> None:
        """Confirm the sandbox is the one the system prompt describes.

        The prompt promises a specific stack -- ffmpeg with drawtext here,
        Blender there. If any of it is missing the entrant discovers it as a
        confusing mid-run failure; better to refuse the trial here, where the
        reason is one line long.

        The predicates are generated from the same manifest the prompt renders
        from, so "the prompt promised it" and "we checked for it" cannot drift
        apart -- which is the whole reason that module exists.
        """
        check = sandbox_manifest.get(self.domain).readiness_check()
        result = await environment.exec(check, timeout_sec=180)
        if "ARENA_ENV_OK" not in (result.stdout or ""):
            raise RuntimeError(
                "sandbox does not match the advertised environment: "
                f"{(result.stderr or result.stdout or '')[-300:]}"
            )
        self.logger.info("environment ready; toolset %s", self._tool_schema_fingerprint)

    # -- the loop ----------------------------------------------------------

    def _debug_system_prompt(self, default: str) -> str:
        """Apply a debug-phase system-prompt override, if the launcher set one.

        Two sidecar paths, passed as agent kwargs by the web launcher during the
        platform's debug phase (used to dial task difficulty). ``replace`` wins
        over ``extra``. These are NOT part of the reproducible task definition;
        the returned text is what gets recorded as the system step, so a
        trajectory always shows exactly what the model was handed.
        """
        # getattr, not attribute access: some callers construct the agent via
        # object.__new__ without running __init__, and an unset override just
        # means "no override".
        replace_path = getattr(self, "system_prompt_replace_path", None)
        extra_path = getattr(self, "system_prompt_extra_path", None)
        if replace_path:
            return Path(replace_path).read_text(encoding="utf-8")
        if extra_path:
            extra = Path(extra_path).read_text(encoding="utf-8")
            return f"{default}\n\n{extra.strip()}\n"
        return default

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        tracker = BudgetTracker(self.budget)
        tools = self._tool_definitions
        system_prompt = build_system_prompt(
            self.budget,
            domain=self.domain,
            native_audio=self.native_audio_observations,
            native_video=self.native_video_observations,
        )
        system_prompt = self._debug_system_prompt(system_prompt)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]
        self._record_step(1, "system", system_prompt)
        self._record_step(2, "user", instruction)

        totals = {"prompt": 0, "completion": 0, "cached": 0, "cost": 0.0}
        empty_replies = 0
        truncations = 0
        self._env_failures = 0

        try:
            while True:
                reason = tracker.exhausted()
                if reason:
                    self._stop_reason = reason
                    self._outcome = "budget_exhausted"
                    self.logger.warning("stopping: %s", reason)
                    break

                started = time.monotonic()
                self._write_progress(tracker, "等待模型回应")
                try:
                    # Clamped to what is left of the wall clock, for exactly
                    # the reason the tool call below is. The budget is checked
                    # *between* steps, so a call started just under it can run
                    # far past: one attempt is request_timeout_sec + margin
                    # (330s by default) and the rate-limit ladder sleeps up to
                    # 420s on top. E2B leaves 300s between our budget and
                    # harbor's own kill, so a single slow reply is already
                    # enough to lose the race -- and losing it means being
                    # cancelled mid-step, with no stop reason, filed as
                    # ``infra_failed`` even when the deliverable is finished
                    # and sitting in /output.
                    #
                    # Running out here is a budget outcome, not a failure: the
                    # entrant spent its wall clock, which is a stopping rule
                    # every entrant shares.
                    response = await asyncio.wait_for(
                        self.adapter.generate(
                            messages, tools, self.budget.max_output_tokens
                        ),
                        timeout=max(1.0, tracker.remaining_wall_clock_sec),
                    )
                except TimeoutError:
                    self._stop_reason = (
                        "wall-clock budget exhausted during a model call "
                        f"({self.budget.wall_clock_sec:.0f}s)"
                    )
                    self._outcome = "budget_exhausted"
                    self.logger.warning("stopping: %s", self._stop_reason)
                    break
                except ModelCallError as e:
                    # The model call is infrastructure, not model behaviour.
                    # Record it and stop; the verifier will see no final.mp4 and
                    # the trial result carries the reason.
                    self._stop_reason = f"model call failed: {e}"
                    self._outcome = "infra_failed"
                    self.logger.error("%s", self._stop_reason)
                    break

                tracker.steps += 1
                tracker.record_usage(response.prompt_tokens, response.completion_tokens)
                totals["prompt"] += response.prompt_tokens
                totals["completion"] += response.completion_tokens
                totals["cached"] += response.cached_tokens
                totals["cost"] += response.cost_usd

                # Two ways a reply can look finished while being nothing of the
                # sort. Both cost us a battle before they were separated out.
                if response.is_empty:
                    empty_replies += 1
                    self.logger.warning(
                        "empty reply from provider (%d/%d)", empty_replies, MAX_EMPTY_REPLIES
                    )
                    if empty_replies > MAX_EMPTY_REPLIES:
                        self._stop_reason = (
                            f"provider returned {empty_replies} empty replies in a row"
                        )
                        self._outcome = "infra_failed"
                        break
                    # Deliberately not appended: asking again with an empty
                    # assistant turn in the history upsets some providers, and
                    # it carries no information anyway.
                    continue
                empty_replies = 0

                messages.append(response.assistant_message)
                atif_calls = [
                    ToolCall(
                        tool_call_id=c.call_id,
                        function_name=c.name,
                        arguments=c.arguments,
                    )
                    for c in response.tool_calls
                ]
                self._record_step(
                    len(self._steps) + 1,  # ATIF step ids are 1-based
                    "agent",
                    response.content or "",
                    reasoning=response.reasoning_content,
                    tool_calls=atif_calls or None,
                    metrics=Metrics(
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        cached_tokens=response.cached_tokens or None,
                        cost_usd=response.cost_usd or None,
                        extra={"latency_sec": round(time.monotonic() - started, 2)},
                    ),
                )

                if response.truncated and not response.tool_calls:
                    # The reply ran into the output cap mid-thought, so whatever
                    # command it was building never arrived. Say so and let it
                    # try again -- silently treating this as "done" is how an
                    # entrant that was still working got failed for making no
                    # video.
                    truncations += 1
                    self.logger.warning(
                        "reply truncated at the output cap (%d/%d)",
                        truncations, MAX_TRUNCATIONS,
                    )
                    if truncations > MAX_TRUNCATIONS:
                        self._stop_reason = (
                            f"reply hit the {self.budget.max_output_tokens}-token output "
                            f"cap {truncations} times in a row"
                        )
                        self._outcome = "budget_exhausted"
                        break
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Your last reply was cut off at the {self.budget.max_output_tokens}"
                            "-token output limit, so no tool call reached me. Keep replies "
                            "short and issue one command at a time."
                        ),
                    })
                    continue
                truncations = 0

                if response.wants_to_stop:
                    self._stop_reason = "model finished"
                    self._outcome = "model_finished"
                    self.logger.info("model finished after %d steps", tracker.steps)
                    break

                observations: list[ObservationResult] = []
                merged_payloads: list[str] = []
                pending_images: list[tuple[str, Path]] = []
                pending_media: list[tuple[str, str, Path]] = []
                for call in response.tool_calls:
                    self._write_progress(
                        tracker, (call.arguments or {}).get("command", call.name) or call.name
                    )
                    payload, images, media = await self._invoke(call, environment, tracker)
                    if self._merge_tool_results:
                        # 见 _merge_tool_results 的说明：这条路上不发 role=tool，
                        # 结果攒起来和图一起并进一条 user 消息。
                        merged_payloads.append(f"[{call.name}] {payload}")
                    else:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "name": call.name,
                                "content": payload,
                            }
                        )
                    observations.append(
                        ObservationResult(source_call_id=call.call_id, content=payload)
                    )
                    pending_images += [(call.name, p) for p in images]
                    pending_media += [(call.name, kind, p) for kind, p in media]

                if self._merge_tool_results:
                    # 一条 user 承载全部：工具输出 + 图。严格交替，见
                    # _merge_tool_results 那段注释。
                    parts: list[dict[str, Any]] = [
                        {"type": "text", "text": "\n\n".join(merged_payloads)}
                    ]
                    if pending_images:
                        image_msg = self._image_message(pending_images, tracker)
                        parts.extend(image_msg["content"])
                    messages.append({"role": "user", "content": parts})
                elif pending_images:
                    messages.append(self._image_message(pending_images, tracker))
                    observations.append(
                        ObservationResult(
                            source_call_id=None,
                            content=[
                                ContentPart(
                                    type="image",
                                    source=ImageSource(
                                        media_type=self._image_media_type(p)
                                        or "image/jpeg",
                                        path=f"images/{p.name}",
                                    ),
                                )
                                for _, p in pending_images
                            ],
                        )
                    )

                if pending_media:
                    messages.append(self._media_message(pending_media))
                    observations.append(ObservationResult(
                        source_call_id=None,
                        content=json.dumps({
                            "native_media_sent": [
                                {"kind": kind, "path": f"media/{path.name}"}
                                for _, kind, path in pending_media
                            ]
                        }, ensure_ascii=False),
                    ))

                self._steps[-1].observation = Observation(results=observations)

                if self._env_failures >= MAX_ENV_FAILURES:
                    # Not the model's failure and not a budget it overspent:
                    # the sandbox stopped answering. Say so, so the trial is
                    # thrown out rather than scored.
                    self._stop_reason = (
                        f"environment failed {self._env_failures} times in a row: "
                        f"{self._last_env_error}"
                    )
                    self._outcome = "infra_failed"
                    self.logger.error("%s", self._stop_reason)
                    break

                self._compact_images(messages)
                self._compact_native_media(messages)
                self._compact_text(messages)
        finally:
            self._finalize(context, tracker, totals)

    def _write_progress(self, tracker: BudgetTracker, note: str) -> None:
        """Leave a breadcrumb the runner can read while this process is busy.

        The agent loop runs inside a harbor subprocess and logs nothing per
        step, so from outside "thinking for four minutes" and "hung" look
        identical -- to us and to whoever is watching the page.
        """
        try:
            path = Path(self.logs_dir) / "progress.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "step": tracker.steps,
                "max_steps": self.budget.max_steps,
                "elapsed_sec": round(tracker.elapsed_sec, 1),
                "note": note[:160],
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # progress reporting must never break a run

    # -- tools -------------------------------------------------------------

    def _undeclared_arguments(self, call: ToolCallRequest) -> list[str]:
        """模型传了、而工具 schema 里没有的字段名。

        拿声明比对，而不是维护一份硬编码的白名单：多出来的原生媒体字段是
        ``_build_tool_definitions`` 按 track 动态加的，写死一份必然漂移。
        """
        if not isinstance(call.arguments, dict):
            return []
        for definition in self._build_tool_definitions():
            function = definition.get("function") or {}
            if function.get("name") != call.name:
                continue
            declared = set(
                (function.get("parameters") or {}).get("properties", {}))
            return sorted(k for k in call.arguments if k not in declared)
        return []

    async def _invoke(
        self, call: ToolCallRequest, environment: BaseEnvironment, tracker: BudgetTracker
    ) -> tuple[str, list[Path], list[tuple[str, Path]]]:
        """Run one tool in the sandbox. Never raises: the model must see errors."""
        if call.parse_error:
            return json.dumps({"ok": False, "error": call.parse_error}), [], []
        if call.name not in self.toolset:
            return (
                json.dumps({
                    "ok": False,
                    "error": f"unknown tool {call.name!r}. Available: {', '.join(self.toolset.names)}",
                }),
                [], [],
            )
        # Return a diagnostic for undeclared arguments instead of silently dropping them.
        unknown = self._undeclared_arguments(call)

        # Cap shell execution by the remaining trial time.
        budget_left = int(tracker.remaining_wall_clock_sec)
        # Use the same default tool timeout in the prompt and in the executor.
        requested = int(call.arguments.get("timeout_sec")
                        or self.budget.tool_timeout_sec)
        allowed = min(requested, self.budget.tool_timeout_sec, max(1, budget_left))
        started = time.monotonic()
        try:
            result = await environment.exec(
                call.arguments.get("command", ""), cwd=WORKDIR,
                timeout_sec=allowed,
            )
        except Exception as e:  # noqa: BLE001 -- backend-specific failures
            # Counted, not just reported. The observation still goes back so a
            # one-off is recoverable by the model, but the run loop watches the
            # tally: see MAX_ENV_FAILURES.
            self._env_failures += 1
            self._last_env_error = f"{type(e).__name__}: {e}"
            return json.dumps({
                "ok": False,
                "error": f"command execution failed in the environment: {self._last_env_error}",
            }), [], []
        self._env_failures = 0

        def clip(text: str | None) -> str:
            text = (text or "").strip()
            return text if len(text) <= MAX_OBSERVATION_CHARS else (
                text[:MAX_OBSERVATION_CHARS] + f"\n... [truncated at {MAX_OBSERVATION_CHARS} chars]"
            )

        requested_images = _as_list_arg(call.arguments.get("image_paths"))
        image_errors: list[str] = []
        images: list[Path] = []
        if requested_images is not None:
            if not isinstance(requested_images, list) or any(
                not isinstance(path, str) for path in requested_images
            ):
                image_errors.append(
                    "image_paths must be a list of absolute path strings"
                )
            else:
                absolute: list[str] = []
                for remote in requested_images:
                    if not PurePosixPath(remote).is_absolute():
                        image_errors.append(
                            f"image path is not absolute: {remote!r}"
                        )
                    elif remote not in absolute:
                        absolute.append(remote)
                fetched, fetch_errors = await self._fetch_images(
                    absolute, environment, tracker
                )
                images.extend(fetched)
                image_errors.extend(fetch_errors)

        media_errors: list[str] = []
        media: list[tuple[str, Path]] = []
        for kind, enabled, remaining in (
            ("audio", self.native_audio_observations, tracker.remaining_audio),
            ("video", self.native_video_observations, tracker.remaining_video),
        ):
            requested = _as_list_arg(call.arguments.get(f"{kind}_paths"))
            if requested is None:
                continue
            if not enabled:
                media_errors.append(f"native {kind} observations are disabled in this track")
                continue
            fetched, errors = await self._fetch_native_media(
                kind, requested, environment, remaining
            )
            media.extend((kind, path) for path in fetched)
            media_errors.extend(errors)
            if kind == "audio":
                tracker.audio_attached += len(fetched)
            else:
                tracker.video_attached += len(fetched)

        payload: dict[str, Any] = {
            "exit_code": result.return_code,
            "stdout": clip(result.stdout),
            "stderr": clip(result.stderr),
        }
        # Distinguish an executor time limit from an unexplained process signal.
        if unknown:
            payload["ignored_arguments"] = unknown
            payload["hint_arguments"] = (
                f"这些字段不在 {call.name} 的参数表里，已被忽略："
                f"{', '.join(unknown)}。拼写接近的正确名字见工具声明。"
            )
        elapsed = time.monotonic() - started
        if result.return_code != 0 and elapsed >= allowed - 2:
            payload["timed_out"] = True
            payload["timeout_sec"] = allowed
            payload["hint"] = (
                f"这条命令在 {allowed} 秒处被同步调用的时限砍掉，不是崩溃、"
                f"也不是内存不足。长活请交给 arena-job（它给稳定 id、状态和"
                f"日志），或者在下次调用里显式传更大的 timeout_sec"
                f"（上限 {self.budget.tool_timeout_sec} 秒）。"
            )
        if requested_images is not None:
            payload.update({
                "images_attached": len(images),
                "image_budget_remaining": tracker.remaining_images,
            })
            if image_errors:
                payload["image_errors"] = image_errors
        if media:
            payload["native_media_attached"] = [
                {"kind": kind, "name": path.name} for kind, path in media
            ]
        if media_errors:
            payload["native_media_errors"] = media_errors
        return json.dumps(payload, ensure_ascii=False), images, media

    async def _fetch_images(
        self, remote_paths: list[str], environment: BaseEnvironment, tracker: BudgetTracker
    ) -> tuple[list[Path], list[str]]:
        allowed = min(self.budget.max_images_per_observation, tracker.remaining_images)
        self._images_dir.mkdir(parents=True, exist_ok=True)
        local: list[Path] = []
        errors: list[str] = []
        if len(remote_paths) > allowed:
            errors.append(
                f"requested {len(remote_paths)} images but only {allowed} fit the "
                "per-call and remaining total visual budget"
            )
        for index, remote in enumerate(remote_paths[:allowed], start=1):
            basename = re.sub(
                r"[^A-Za-z0-9._-]+", "_", Path(remote).name
            ) or "image"
            digest = hashlib.sha256(remote.encode()).hexdigest()[:8]
            dest = self._images_dir / (
                f"step{tracker.steps:03d}_{index:02d}_{digest}_{basename}"
            )
            try:
                await environment.download_file(remote, dest)
            except Exception as e:  # noqa: BLE001
                self.logger.warning("could not fetch %s: %s", remote, e)
                errors.append(
                    f"could not fetch {remote!r}: {type(e).__name__}: {e}"
                )
                continue
            if dest.stat().st_size > MAX_IMAGE_BYTES:
                errors.append(
                    f"image {remote!r} is larger than "
                    f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB; create a smaller preview"
                )
                dest.unlink(missing_ok=True)
                continue
            # A preview can fit the local limit but exceed the gateway limit after base64 encoding.
            _shrink_image_for_gateway(dest)
            if self._image_media_type(dest) is None:
                errors.append(f"unsupported or invalid image file: {remote!r}")
                dest.unlink(missing_ok=True)
                continue
            local.append(dest)
        tracker.images_attached += len(local)
        return local, errors

    async def _fetch_native_media(
        self,
        kind: str,
        requested: Any,
        environment: BaseEnvironment,
        remaining: int,
    ) -> tuple[list[Path], list[str]]:
        if not isinstance(requested, list) or any(not isinstance(p, str) for p in requested):
            return [], [f"{kind}_paths must be a list of absolute path strings"]
        absolute = []
        errors = []
        for remote in requested:
            if not PurePosixPath(remote).is_absolute():
                errors.append(f"{kind} path is not absolute: {remote!r}")
            elif remote not in absolute:
                absolute.append(remote)
        allowed = min(1, remaining)
        if len(absolute) > allowed:
            errors.append(
                f"requested {len(absolute)} {kind} files but only {allowed} fit the "
                "per-call and remaining total native media budget"
            )
        self._media_dir.mkdir(parents=True, exist_ok=True)
        fetched = []
        max_bytes = MAX_AUDIO_BYTES if kind == "audio" else MAX_VIDEO_BYTES
        for remote in absolute[:allowed]:
            basename = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(remote).name) or kind
            digest = hashlib.sha256(remote.encode()).hexdigest()[:8]
            destination = self._media_dir / (
                f"step_{len(getattr(self, '_steps', [])):03d}_{digest}_{basename}"
            )
            try:
                await environment.download_file(remote, destination)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"could not fetch {remote!r}: {type(exc).__name__}: {exc}")
                continue
            if destination.stat().st_size > max_bytes:
                errors.append(
                    f"{kind} {remote!r} is larger than {max_bytes // (1024 * 1024)} MB; "
                    "create a shorter or more compressed observation"
                )
                destination.unlink(missing_ok=True)
                continue
            if self._native_media_type(destination, kind) is None:
                errors.append(f"unsupported or invalid native {kind} file: {remote!r}")
                destination.unlink(missing_ok=True)
                continue
            fetched.append(destination)
        return fetched, errors

    @staticmethod
    def _native_media_type(path: Path, kind: str) -> str | None:
        try:
            with path.open("rb") as stream:
                head = stream.read(16)
        except OSError:
            return None
        if kind == "audio":
            if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
                return "audio/wav"
            if head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
                return "audio/mpeg"
        if kind == "video":
            if len(head) >= 12 and head[4:8] == b"ftyp":
                return "video/mp4"
            if head[:4] == b"\x1aE\xdf\xa3":
                return "video/webm"
        return None

    def _media_message(self, media: list[tuple[str, str, Path]]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{
            "type": "text",
            "text": f"Native media selected by the preceding Bash call ({len(media)} file(s)):",
        }]
        for _, kind, path in media:
            mime = self._native_media_type(path, kind)
            raw = path.read_bytes()
            data = base64.b64encode(raw).decode()
            if kind == "audio":
                parts.append({
                    "type": "input_audio",
                    "input_audio": {
                        "data": data,
                        "format": "wav" if mime == "audio/wav" else "mp3",
                    },
                })
            else:
                parts.append({
                    "type": "video_url",
                    "video_url": {"url": f"data:{mime};base64,{data}"},
                })
            self._sent_media.append({
                "kind": kind,
                "path": f"media/{path.name}",
                "media_type": mime,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
        return {"role": "user", "content": parts}

    @staticmethod
    def _image_media_type(path: Path) -> str | None:
        """Recognise portable visual formats without a host-side media stack."""
        try:
            with path.open("rb") as fh:
                head = fh.read(16)
        except OSError:
            return None
        if head.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            return "image/webp"
        return None

    def _image_message(
        self, images: list[tuple[str, Path]], tracker: BudgetTracker
    ) -> dict[str, Any]:
        """Images ride in a user message.

        Tool-result messages are text-only in the OpenAI protocol, so a frame
        cannot be returned inside one. Attaching them as the next user turn is
        the portable way to put pixels in front of the model.
        """
        parts: list[dict[str, Any]] = [{
            "type": "text",
            "text": f"Frames from {', '.join(sorted({n for n, _ in images}))} "
                    f"({len(images)} image(s); {tracker.remaining_images} left in budget):",
        }]
        for _, path in images:
            data = base64.b64encode(path.read_bytes()).decode()
            media_type = self._image_media_type(path) or "image/jpeg"
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{data}"},
            })
        return {"role": "user", "content": parts}

    def _compact_images(self, messages: list[dict[str, Any]]) -> None:
        """Drop pixels from all but the most recent image observations.

        Frames are by far the heaviest thing in the window and stale ones are
        rarely re-read. Harbor's computer_1 agent trims old screenshots the
        same way and for the same reason.
        """
        keep = self.budget.keep_recent_image_observations
        image_msgs = [
            m for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
        ]
        for msg in image_msgs[:-keep] if keep else image_msgs:
            n = sum(1 for p in msg["content"] if p.get("type") == "image_url")
            label = next(
                (p["text"] for p in msg["content"] if p.get("type") == "text"), ""
            )
            msg["content"] = [{
                "type": "text",
                "text": f"[{n} earlier image(s) removed from context to save room. {label}]",
            }]

    @staticmethod
    def _compact_native_media(messages: list[dict[str, Any]]) -> None:
        """Keep only the newest raw audio/video bytes in provider context."""
        media_messages = [
            message for message in messages
            if message.get("role") == "user" and isinstance(message.get("content"), list)
            and any(
                part.get("type") in ("input_audio", "video_url")
                for part in message["content"]
            )
        ]
        for message in media_messages[:-1]:
            kinds = [
                part.get("type") for part in message["content"]
                if part.get("type") in ("input_audio", "video_url")
            ]
            message["content"] = [{
                "type": "text",
                "text": f"[Earlier native media removed from context: {', '.join(kinds)}]",
            }]

    def _compact_text(self, messages: list[dict[str, Any]]) -> None:
        """Collapse all but the most recent command outputs to a one-liner.

        The trajectory on disk keeps everything -- this only shrinks what we
        re-send to the model. Which command ran and whether it worked is what
        stays useful when looking back; the 4000 characters of ffprobe output
        are not, and re-sending them every step is what makes the window grow
        without bound.
        """
        keep = self.budget.keep_recent_text_observations
        if keep <= 0:
            return

        commands: dict[str, str] = {}
        for msg in messages:
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if isinstance(args, dict):
                    commands[tc.get("id")] = args.get("command", fn.get("name", ""))

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        for msg in tool_msgs[:-keep]:
            content = msg.get("content")
            if not isinstance(content, str) or '"compacted"' in content:
                continue
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                payload = {}
            command = (commands.get(msg.get("tool_call_id")) or "").replace("\n", " ")
            stub = json.dumps({
                "compacted": True,
                "command": command[:160],
                "exit_code": payload.get("exit_code"),
                "stdout_lines": len((payload.get("stdout") or "").splitlines()),
                "stderr_lines": len((payload.get("stderr") or "").splitlines()),
                "note": "output dropped to save context; re-run if you need it",
            }, ensure_ascii=False)
            # A one-word answer costs less than a note explaining it was dropped.
            if len(stub) < len(content):
                msg["content"] = stub

    # -- trajectory --------------------------------------------------------

    def _record_step(
        self,
        step_id: int,
        source: str,
        message: str,
        reasoning: str | None = None,
        tool_calls: list[ToolCall] | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self._steps.append(
            Step(
                step_id=step_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source=source,  # type: ignore[arg-type]
                model_name=self.model_name if source == "agent" else None,
                message=message,
                reasoning_content=reasoning,
                tool_calls=tool_calls,
                metrics=metrics,
            )
        )

    def _finalize(
        self, context: AgentContext, tracker: BudgetTracker, totals: dict
    ) -> None:
        trajectory = Trajectory(
            agent=ATIFAgent(
                name=self.name(),
                version=AGENT_VERSION,
                model_name=self.model_name,
                tool_definitions=self._tool_definitions,
                extra={
                    "system_prompt_version": SYSTEM_PROMPT_VERSION,
                    "tool_schema_fingerprint": self._tool_schema_fingerprint,
                },
            ),
            steps=self._steps,
            notes=self._stop_reason,
            final_metrics=FinalMetrics(
                total_prompt_tokens=totals["prompt"],
                total_completion_tokens=totals["completion"],
                total_cached_tokens=totals["cached"] or None,
                total_cost_usd=totals["cost"] or None,
                total_steps=tracker.steps,
                extra=tracker.summary(),
            ),
            extra=self.run_manifest(tracker),
        )
        try:
            (Path(self.logs_dir) / "outcome.json").write_text(
                json.dumps({"outcome": self._outcome, "stop_reason": self._stop_reason},
                           ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass  # the trajectory is the record of truth; this is a convenience

        out = Path(self.logs_dir) / "trajectory.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(trajectory.model_dump_json(indent=2), encoding="utf-8")

        context.n_input_tokens = totals["prompt"]
        context.n_output_tokens = totals["completion"]
        context.n_cache_tokens = totals["cached"]
        context.cost_usd = totals["cost"]
        context.metadata = {
            **(context.metadata or {}),
            **self.run_manifest(tracker),
        }

    def run_manifest(self, tracker: BudgetTracker | None = None) -> dict[str, Any]:
        """Everything that must match between two comparable trials.

        Diff this between runs: only ``model`` may differ. Anything else means
        the comparison is measuring us, not the models.
        """
        manifest: dict[str, Any] = {
            "reference_agent_version": AGENT_VERSION,
            "system_prompt_version": SYSTEM_PROMPT_VERSION,
            # The template's shape and this domain's own prose move
            # independently; recording only the shape would let an edit to the
            # interior brief pass as the same prompt.
            "domain_prompt_version": domain_prompt(self.domain).version,
            # Two backends do not present the same sandbox: budgets differ,
            # and a backend that does not enforce the egress policy gets a
            # different network paragraph under one SYSTEM_PROMPT_VERSION. Without
            # this key `compare_runs.py` reads two trials from different
            # backends as "the only difference is the model", which is false
            # and is exactly the claim that script exists to guarantee.
            "sandbox": os.environ.get("ARENA_SANDBOX", "e2b").lower(),
            "tool_schema_fingerprint": self._tool_schema_fingerprint,
            "domain": self.domain,
            "tool_names": self.toolset.names,
            "observation_channels": {
                "image": True,
                "native_audio": self.native_audio_observations,
                "native_video": self.native_video_observations,
            },
            "native_media_sent": self._sent_media,
            "budget": self.budget.to_dict(),
            "model_config": self.model_config.to_dict(),
        }
        if tracker is not None:
            manifest["usage"] = tracker.summary()
            manifest["stop_reason"] = self._stop_reason
        return manifest
