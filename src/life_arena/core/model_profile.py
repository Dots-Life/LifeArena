"""评测使用的模型请求配置。"""

from __future__ import annotations
import copy
import re
from typing import Any, Literal
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CredentialRef(Settings):
    env: str
    header: str = "Authorization"
    scheme: str = "Bearer"

    @model_validator(mode="after")
    def valid_names(self):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.env):
            raise ValueError("credential.env must be an environment variable name")
        if not re.fullmatch(r"[A-Za-z0-9-]+", self.header):
            raise ValueError("invalid credential header")
        return self


class ModelCapabilities(Settings):
    tools: bool
    images: bool = False
    reasoning: Literal["none", "reasoning_content"] = "none"


class ModelProfile(Settings):
    name: str
    api_model: str
    endpoint: str
    credential: CredentialRef
    #: openai_responses（GPT）和 anthropic_messages（Claude）只给评测用，为的是带回
    #: 加密思考：harness 自己说这个协议时原样转发，否则经 litellm 翻译。
    protocol: Literal["openai_chat", "openai_responses", "anthropic_messages"] = "openai_chat"
    output_token_parameter: Literal["max_tokens", "max_completion_tokens"] = (
        "max_tokens"
    )
    capabilities: ModelCapabilities
    parameters: dict[str, Any] = Field(default_factory=dict)
    effort_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    thinking_pattern: str

    @model_validator(mode="after")
    def valid_wire_contract(self):
        url = urlsplit(self.endpoint)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("model.endpoint must be an HTTP(S) base URL")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError(
                "model.endpoint cannot contain credentials, query or fragment"
            )
        reserved = {
            "model",
            "messages",
            "tools",
            "stream",
            "stream_options",
            "max_tokens",
            "max_completion_tokens",
            "n",
            "input",
            "include",
            "max_output_tokens",
        }
        for params in (self.parameters, *self.effort_parameters.values()):
            invalid = reserved.intersection(params)
            if invalid:
                raise ValueError(
                    f"model parameters override another owner: {sorted(invalid)}"
                )
        overlap = set(self.parameters).intersection(
            key for params in self.effort_parameters.values() for key in params
        )
        if overlap:
            raise ValueError(
                f"parameters and effort_parameters share fields: {sorted(overlap)}"
            )
        return self

    def request_parameters(self, effort: str | None) -> dict[str, Any]:
        if effort is None:
            if self.effort_parameters:
                raise ValueError(
                    f"model {self.name}: effort must be selected explicitly"
                )
            return copy.deepcopy(self.parameters)
        if effort not in self.effort_parameters:
            raise ValueError(f"model {self.name} does not declare effort {effort!r}")
        return copy.deepcopy({**self.parameters, **self.effort_parameters[effort]})
